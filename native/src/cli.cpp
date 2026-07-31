#include "puzzle_native.h"

// 原生命令行入口，用于不经过 Python 的部署与快速诊断。

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::cerr << "usage: puzzle_native_cli <white|poker> <input.jpg> <result.json> [debug.jpg]\n";
        return 2;
    }
    std::ifstream input(argv[2], std::ios::binary);
    std::vector<unsigned char> image((std::istreambuf_iterator<char>(input)), {});
    const bool debug = argc == 5;
    const std::string options = std::string("{\"mode\":\"") + argv[1] + "\",\"solve\":true,\"debug\":" + (debug ? "true" : "false") + "}";
    PuzzleBuffer result{}, debug_image{};
    const int status = puzzle_solve(image.data(), image.size(), options.c_str(), &result, &debug_image);
    if (status != 0) {
        std::cerr << "native ABI error: " << status << '\n';
        return 3;
    }
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<const char*>(result.data), static_cast<std::streamsize>(result.size));
    if (debug && debug_image.size) {
        std::ofstream debug_output(argv[4], std::ios::binary);
        debug_output.write(reinterpret_cast<const char*>(debug_image.data), static_cast<std::streamsize>(debug_image.size));
    }
    const std::string json_text(reinterpret_cast<const char*>(result.data), result.size);
    puzzle_free_buffer(&result);
    puzzle_free_buffer(&debug_image);
    std::cout << json_text << '\n';
    return json_text.find("\"ok\": true") != std::string::npos ? 0 : 1;
}
