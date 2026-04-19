NVCC      = nvcc
CXX       = g++
NVCCFLAGS = -std=c++17 -O2 -I./include
CXXFLAGS  = -std=c++17 -O2 -I./include
BUILD_DIR = build

all: $(BUILD_DIR)/client_pipeline $(BUILD_DIR)/data_server

$(BUILD_DIR)/client_pipeline: client/client_pipeline.cu
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ client/client_pipeline.cu -lpthread

$(BUILD_DIR)/data_server: server/data_server.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ server/data_server.cpp

clean:
	rm -rf $(BUILD_DIR)
