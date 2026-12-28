/*
 * rtsp_demuxer.c — RTSP → PCM/RGB bridge for Python (ctypes)
 *
 * Connects to an RTSP stream (e.g. a Tapo camera), demuxes and decodes it
 * with FFmpeg, and exposes:
 *
 *   - audio : 16 kHz mono int16 samples in a 5-second ring buffer
 *   - video : a small queue of RGB24 frames (YUV → RGB converted with swscale)
 *
 * Every entry point takes an opaque StreamContext* and is safe to call from
 * Python via ctypes. Failures are reported through rtsp_get_error().
 *
 * Lifecycle:
 *   ctx = rtsp_create(url);
 *   rtsp_start(ctx);
 *   rtsp_wait_ready(ctx, 10000);        // block until first frame (or timeout)
 *   rtsp_get_audio(...) / rtsp_get_video_frame(...)
 *   rtsp_stop(ctx);                     // joins the worker and frees ctx
 *
 * Build: make   →  librtsp_demuxer.so
 */

#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>

#include <libavutil/error.h>
#include <libavutil/log.h>
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>

#define AUDIO_RING_BUFFER_SIZE (16000 * 5) /* 5 s @ 16 kHz mono int16 */
#define VIDEO_QUEUE_SIZE 8                /* ~0.5 s @ 15 fps; oldest frames are dropped */
#define PCM_SCRATCH_SAMPLES 32768         /* worst-case size of one resampled frame */

typedef struct {
    char url[512];

    pthread_t worker_thread;
    atomic_bool thread_started; /* worker thread was created */
    atomic_bool running;        /* shutdown requested */
    atomic_bool worker_alive;   /* decode_loop is still executing */
    atomic_bool ready;          /* first frame decoded */
    atomic_bool stopped;        /* rtsp_stop() already ran (idempotency) */

    /* --- audio ring buffer (protected by audio_mutex) --- */
    pthread_mutex_t audio_mutex;
    int16_t audio_buffer[AUDIO_RING_BUFFER_SIZE];
    int head;
    int tail;
    int count;

    /* --- video frame queue: RGB24 frames (protected by video_mutex) --- */
    pthread_mutex_t video_mutex;
    AVFrame **video_queue; /* allocated by the worker once dims are known */
    int video_q_head;
    int video_q_tail;
    int video_q_count;
    int width; /* 0 until the stream is probed */
    int height;

    /* --- readiness signalling (protected by ready_mutex) --- */
    pthread_mutex_t ready_mutex;
    pthread_cond_t ready_cond;

    /* --- diagnostics --- */
    pthread_mutex_t error_mutex;
    char error_msg[256];
} StreamContext;

void rtsp_stop(StreamContext *ctx); /* forward declaration: used by rtsp_create */

static void set_error(StreamContext *ctx, const char *fmt, ...) {
    if (!ctx) return;
    va_list ap;
    va_start(ap, fmt);
    pthread_mutex_lock(&ctx->error_mutex);
    vsnprintf(ctx->error_msg, sizeof(ctx->error_msg), fmt, ap);
    pthread_mutex_unlock(&ctx->error_mutex);
    va_end(ap);
}

/* Wake up everyone blocked in rtsp_wait_ready(). */
static void broadcast_ready(StreamContext *ctx) {
    pthread_mutex_lock(&ctx->ready_mutex);
    pthread_cond_broadcast(&ctx->ready_cond);
    pthread_mutex_unlock(&ctx->ready_mutex);
}

static void mark_ready(StreamContext *ctx) {
    bool expected = false;
    if (!atomic_compare_exchange_strong(&ctx->ready, &expected, true))
        return; /* already announced */
    /* Set + broadcast under the same mutex so wait_ready() can't miss it. */
    pthread_mutex_lock(&ctx->ready_mutex);
    pthread_cond_broadcast(&ctx->ready_cond);
    pthread_mutex_unlock(&ctx->ready_mutex);
}

/* Allocate (or reallocate) the RGB24 frames backing the video queue. */
static int allocate_video_queue(StreamContext *ctx, int width, int height) {
    if (width <= 0 || height <= 0)
        return -1;
    for (int i = 0; i < VIDEO_QUEUE_SIZE; i++) {
        AVFrame *f = av_frame_alloc();
        if (!f)
            return -1;
        f->format = AV_PIX_FMT_RGB24;
        f->width = width;
        f->height = height;
        if (av_frame_get_buffer(f, 32) < 0) {
            av_frame_free(&f);
            return -1;
        }
        ctx->video_queue[i] = f;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Background worker: read → demux → decode → ring/queue              */
/* ------------------------------------------------------------------ */

static void *decode_loop(void *arg) {
    StreamContext *ctx = (StreamContext *)arg;

    AVFormatContext *fmt_ctx = NULL;
    AVDictionary *opts = NULL;
    AVCodecContext *audio_dec = NULL;
    AVCodecContext *video_dec = NULL;
    SwrContext *swr = NULL;
    struct SwsContext *sws = NULL;
    AVPacket *pkt = NULL;
    AVFrame *frame = NULL;
    int16_t *pcm = NULL;
    int audio_idx = -1, video_idx = -1;
    bool video_queue_ready = false;
    bool announced = false;
    const AVCodec *codec = NULL;
    char errbuf[AV_ERROR_MAX_STRING_SIZE];
    int ret;

    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    av_dict_set(&opts, "timeout", "5000000", 0);   /* socket timeout, µs (FFmpeg ≥ 6) */
    av_dict_set(&opts, "stimeout", "5000000", 0);  /* legacy alias; ignored if unknown */

    ret = avformat_open_input(&fmt_ctx, ctx->url, NULL, &opts);
    av_dict_free(&opts);
    if (ret < 0) {
        av_make_error_string(errbuf, sizeof(errbuf), ret);
        set_error(ctx, "cannot open stream: %s", errbuf);
        goto done;
    }

    ret = avformat_find_stream_info(fmt_ctx, NULL);
    if (ret < 0) {
        av_make_error_string(errbuf, sizeof(errbuf), ret);
        set_error(ctx, "cannot probe stream: %s", errbuf);
        goto done;
    }

    for (unsigned int i = 0; i < fmt_ctx->nb_streams; i++) {
        if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && audio_idx < 0)
            audio_idx = (int)i;
        else if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && video_idx < 0)
            video_idx = (int)i;
    }
    if (audio_idx < 0 && video_idx < 0) {
        set_error(ctx, "no audio or video streams found");
        goto done;
    }

    /* --- audio: decode + resample to 16 kHz mono S16 --- */
    if (audio_idx >= 0) {
        codec = avcodec_find_decoder(fmt_ctx->streams[audio_idx]->codecpar->codec_id);
        if (!codec) {
            set_error(ctx, "no FFmpeg decoder for the audio codec");
        } else {
            audio_dec = avcodec_alloc_context3(codec);
            if (!audio_dec ||
                avcodec_parameters_to_context(audio_dec, fmt_ctx->streams[audio_idx]->codecpar) < 0 ||
                avcodec_open2(audio_dec, codec, NULL) < 0) {
                set_error(ctx, "cannot open audio decoder");
                avcodec_free_context(&audio_dec);
            } else {
                AVChannelLayout out_layout = {0};
                av_channel_layout_default(&out_layout, 1);
                if (swr_alloc_set_opts2(&swr,
                                        &out_layout, AV_SAMPLE_FMT_S16, 16000,
                                        &audio_dec->ch_layout, audio_dec->sample_fmt,
                                        audio_dec->sample_rate,
                                        0, NULL) < 0 ||
                    swr_init(swr) < 0) {
                    set_error(ctx, "cannot init audio resampler");
                    swr_free(&swr);
                }
                av_channel_layout_uninit(&out_layout);
            }
        }
    }

    /* --- video: decode + convert to RGB24 --- */
    if (video_idx >= 0) {
        codec = avcodec_find_decoder(fmt_ctx->streams[video_idx]->codecpar->codec_id);
        if (!codec) {
            set_error(ctx, "no FFmpeg decoder for the video codec");
        } else {
            video_dec = avcodec_alloc_context3(codec);
            if (!video_dec ||
                avcodec_parameters_to_context(video_dec, fmt_ctx->streams[video_idx]->codecpar) < 0 ||
                avcodec_open2(video_dec, codec, NULL) < 0) {
                set_error(ctx, "cannot open video decoder");
                avcodec_free_context(&video_dec);
            } else {
                pthread_mutex_lock(&ctx->video_mutex);
                ctx->width = video_dec->width;
                ctx->height = video_dec->height;
                pthread_mutex_unlock(&ctx->video_mutex);
                if (ctx->width > 0 && ctx->height > 0 &&
                    allocate_video_queue(ctx, ctx->width, ctx->height) == 0)
                    video_queue_ready = true;
                /* else: dimensions unknown until the first frame arrives */
            }
        }
    }

    pkt = av_packet_alloc();
    frame = av_frame_alloc();
    pcm = (int16_t *)malloc(PCM_SCRATCH_SAMPLES * sizeof(int16_t));
    if (!pkt || !frame || !pcm) {
        set_error(ctx, "out of memory");
        goto done;
    }

    while (atomic_load(&ctx->running)) {
        ret = av_read_frame(fmt_ctx, pkt);
        if (ret < 0) {
            if (atomic_load(&ctx->running)) { /* not a deliberate rtsp_stop() */
                av_make_error_string(errbuf, sizeof(errbuf), ret);
                if (ret == AVERROR_EOF)
                    set_error(ctx, "stream ended (EOF: publisher stopped?)");
                else
                    set_error(ctx, "stream read error: %s (camera disconnected?)", errbuf);
            }
            break;
        }

        /* ----- audio ----- */
        if (pkt->stream_index == audio_idx && audio_dec && swr) {
            if (avcodec_send_packet(audio_dec, pkt) == 0) {
                while (avcodec_receive_frame(audio_dec, frame) == 0) {
                    int max_dst = av_rescale_rnd(frame->nb_samples, 16000,
                                                 audio_dec->sample_rate, AV_ROUND_UP);
                    if (max_dst > PCM_SCRATCH_SAMPLES)
                        max_dst = PCM_SCRATCH_SAMPLES;
                    uint8_t *out_ptr = (uint8_t *)pcm;
                    int converted = swr_convert(swr, &out_ptr, max_dst,
                                                (const uint8_t **)frame->data,
                                                frame->nb_samples);
                    if (converted < 0)
                        converted = 0;

                    pthread_mutex_lock(&ctx->audio_mutex);
                    for (int i = 0; i < converted; i++) {
                        ctx->audio_buffer[ctx->tail] = pcm[i];
                        ctx->tail = (ctx->tail + 1) % AUDIO_RING_BUFFER_SIZE;
                        if (ctx->count < AUDIO_RING_BUFFER_SIZE) {
                            ctx->count++;
                        } else {
                            /* buffer full: drop the oldest sample */
                            ctx->head = (ctx->head + 1) % AUDIO_RING_BUFFER_SIZE;
                        }
                    }
                    pthread_mutex_unlock(&ctx->audio_mutex);

                    if (!announced) {
                        announced = true;
                        mark_ready(ctx);
                    }
                }
            }
        /* ----- video ----- */
        } else if (pkt->stream_index == video_idx && video_dec) {
            if (avcodec_send_packet(video_dec, pkt) == 0) {
                while (avcodec_receive_frame(video_dec, frame) == 0) {
                    /* Lazily create the scaler / queue on the first frame. */
                    if (!video_queue_ready) {
                        pthread_mutex_lock(&ctx->video_mutex);
                        int w = ctx->width, h = ctx->height;
                        pthread_mutex_unlock(&ctx->video_mutex);
                        if (w <= 0 || h <= 0) {
                            w = frame->width;
                            h = frame->height;
                            if (w > 0 && h > 0 &&
                                allocate_video_queue(ctx, w, h) == 0) {
                                pthread_mutex_lock(&ctx->video_mutex);
                                ctx->width = w;
                                ctx->height = h;
                                pthread_mutex_unlock(&ctx->video_mutex);
                                video_queue_ready = true;
                            }
                        } else {
                            video_queue_ready = true;
                        }
                        if (!video_queue_ready)
                            continue; /* dimensions still unknown */
                    }
                    if (!sws) {
                        sws = sws_getContext(frame->width, frame->height, frame->format,
                                             frame->width, frame->height,
                                             AV_PIX_FMT_RGB24, SWS_BILINEAR,
                                             NULL, NULL, NULL);
                        if (!sws) {
                            set_error(ctx, "cannot init video scaler");
                            goto done;
                        }
                    }

                    pthread_mutex_lock(&ctx->video_mutex);
                    if (ctx->video_q_count == VIDEO_QUEUE_SIZE) {
                        /* Queue full: drop the oldest frame to keep latency low. */
                        ctx->video_q_head = (ctx->video_q_head + 1) % VIDEO_QUEUE_SIZE;
                        ctx->video_q_count--;
                    }
                    AVFrame *target = ctx->video_queue[ctx->video_q_tail];
                    sws_scale(sws, (const uint8_t *const *)frame->data, frame->linesize,
                              0, frame->height, target->data, target->linesize);
                    ctx->video_q_tail = (ctx->video_q_tail + 1) % VIDEO_QUEUE_SIZE;
                    ctx->video_q_count++;
                    pthread_mutex_unlock(&ctx->video_mutex);

                    if (!announced) {
                        announced = true;
                        mark_ready(ctx);
                    }
                }
            }
        }
        av_packet_unref(pkt);
    }

done:
    atomic_store(&ctx->worker_alive, false);
    broadcast_ready(ctx); /* wake waiters so they can observe a failure */

    if (pcm) free(pcm);
    av_frame_free(&frame);
    av_packet_free(&pkt);
    if (sws) sws_freeContext(sws);
    if (swr) swr_free(&swr);
    if (audio_dec) avcodec_free_context(&audio_dec);
    if (video_dec) avcodec_free_context(&video_dec);
    avformat_close_input(&fmt_ctx);
    return NULL;
}

/* ------------------------------------------------------------------ */
/* C API for Python ctypes                                             */
/* ------------------------------------------------------------------ */

StreamContext *rtsp_create(const char *url) {
    if (!url || !*url)
        return NULL;

    StreamContext *ctx = (StreamContext *)calloc(1, sizeof(StreamContext));
    if (!ctx)
        return NULL;
    strncpy(ctx->url, url, sizeof(ctx->url) - 1);

    avformat_network_init();
    av_log_set_level(AV_LOG_WARNING); /* library should stay quiet; errors still shown */

    pthread_mutex_init(&ctx->audio_mutex, NULL);
    pthread_mutex_init(&ctx->video_mutex, NULL);
    pthread_mutex_init(&ctx->ready_mutex, NULL);
    pthread_cond_init(&ctx->ready_cond, NULL);
    pthread_mutex_init(&ctx->error_mutex, NULL);

    ctx->video_queue = (AVFrame **)calloc(VIDEO_QUEUE_SIZE, sizeof(AVFrame *));
    if (!ctx->video_queue) {
        rtsp_stop(ctx);
        return NULL;
    }
    return ctx;
}

int rtsp_start(StreamContext *ctx) {
    if (!ctx)
        return -1;
    bool expected = false;
    if (!atomic_compare_exchange_strong(&ctx->running, &expected, true)) {
        set_error(ctx, "stream already started");
        return -1;
    }
    if (pthread_create(&ctx->worker_thread, NULL, decode_loop, ctx) != 0) {
        atomic_store(&ctx->running, false);
        set_error(ctx, "cannot create worker thread");
        return -1;
    }
    /* Thread exists and has not exited: alive from here until decode_loop's
     * done: label. Set here (not in the thread) so callers that check
     * is_alive() right after rtsp_start() never see a false negative. */
    atomic_store(&ctx->worker_alive, true);
    atomic_store(&ctx->thread_started, true);
    return 0;
}

/* 1 while the decode loop is running, 0 once it exited (stream ended/died). */
int rtsp_is_alive(StreamContext *ctx) {
    return (ctx && atomic_load(&ctx->worker_alive)) ? 1 : 0;
}

/*
 * Block until the first frame is decoded (or the worker dies).
 * Returns 1 if ready, 0 on timeout or stream failure.
 * timeout_ms: maximum wait in milliseconds.
 */
int rtsp_wait_ready(StreamContext *ctx, int timeout_ms) {
    if (!ctx)
        return 0;

    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += timeout_ms / 1000;
    deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&ctx->ready_mutex);
    while (!atomic_load(&ctx->ready) && atomic_load(&ctx->worker_alive)) {
        if (pthread_cond_timedwait(&ctx->ready_cond, &ctx->ready_mutex, &deadline) == ETIMEDOUT)
            break;
    }
    int result = atomic_load(&ctx->ready);
    pthread_mutex_unlock(&ctx->ready_mutex);
    return result;
}

int rtsp_get_audio(StreamContext *ctx, int16_t *out_buffer, int max_samples) {
    if (!ctx || !out_buffer || max_samples <= 0)
        return 0;
    pthread_mutex_lock(&ctx->audio_mutex);
    int read_count = 0;
    while (read_count < max_samples && ctx->count > 0) {
        out_buffer[read_count++] = ctx->audio_buffer[ctx->head];
        ctx->head = (ctx->head + 1) % AUDIO_RING_BUFFER_SIZE;
        ctx->count--;
    }
    pthread_mutex_unlock(&ctx->audio_mutex);
    return read_count;
}

/*
 * Fill width/height/channels with the stream geometry.
 * Returns 1 once known, 0 while still probing (or no video stream).
 */
int rtsp_get_video_info(StreamContext *ctx, int *width, int *height, int *channels) {
    if (!ctx || !width || !height || !channels)
        return 0;
    *width = *height = *channels = 0;
    pthread_mutex_lock(&ctx->video_mutex);
    *width = ctx->width;
    *height = ctx->height;
    pthread_mutex_unlock(&ctx->video_mutex);
    if (*width > 0 && *height > 0) {
        *channels = 3; /* frames are converted to RGB24 */
        return 1;
    }
    return 0;
}

/*
 * Copy the next decoded frame into out_buffer as RGB24.
 * width/height/channels must match rtsp_get_video_info().
 * Returns bytes written (width*height*3), or 0 if no frame is available.
 */
int rtsp_get_video_frame(StreamContext *ctx, uint8_t *out_buffer,
                         int width, int height, int channels) {
    if (!ctx || !out_buffer || channels != 3)
        return 0;
    pthread_mutex_lock(&ctx->video_mutex);
    int size = 0;
    if (ctx->video_q_count > 0 && ctx->width == width && ctx->height == height) {
        AVFrame *f = ctx->video_queue[ctx->video_q_head];
        size = ctx->width * ctx->height * 3;
        memcpy(out_buffer, f->data[0], (size_t)size);
        ctx->video_q_head = (ctx->video_q_head + 1) % VIDEO_QUEUE_SIZE;
        ctx->video_q_count--;
    }
    pthread_mutex_unlock(&ctx->video_mutex);
    return size;
}

/* Join the worker, free all frames and the context itself. Idempotent.
 * Do not use the handle after calling this. */
void rtsp_stop(StreamContext *ctx) {
    if (!ctx)
        return;
    bool expected = false;
    if (!atomic_compare_exchange_strong(&ctx->stopped, &expected, true))
        return; /* already stopped */

    atomic_store(&ctx->running, false);
    if (atomic_load(&ctx->thread_started))
        pthread_join(ctx->worker_thread, NULL);
    broadcast_ready(ctx); /* release anyone still waiting */

    pthread_mutex_lock(&ctx->video_mutex);
    for (int i = 0; i < VIDEO_QUEUE_SIZE; i++) {
        if (ctx->video_queue[i])
            av_frame_free(&ctx->video_queue[i]);
        ctx->video_queue[i] = NULL;
    }
    pthread_mutex_unlock(&ctx->video_mutex);

    free(ctx->video_queue);
    pthread_mutex_destroy(&ctx->audio_mutex);
    pthread_mutex_destroy(&ctx->video_mutex);
    pthread_mutex_destroy(&ctx->ready_mutex);
    pthread_cond_destroy(&ctx->ready_cond);
    pthread_mutex_destroy(&ctx->error_mutex);
    free(ctx);
}

/* Human-readable last error (empty string if none). Valid until ctx is freed. */
const char *rtsp_get_error(StreamContext *ctx) {
    if (!ctx)
        return "";
    return ctx->error_msg;
}