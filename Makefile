CC = gcc
CFLAGS = -O3 -Wall -fPIC
LDFLAGS = -shared -lavformat -lavcodec -lswresample -lswscale -lavutil -lpthread
 
SRC = src/rtsp_demuxer.c
TARGET = librtsp_demuxer.so
 
all: $(TARGET)
 
$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)
	@echo "Successfully built $(TARGET)!"
 
clean:
	rm -f $(TARGET)
	@echo "Cleaned up."
