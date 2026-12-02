FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . .

RUN make CXX=g++ CXXFLAGS="-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread" all

CMD ["sh", "-c", "make test && make bench"]
