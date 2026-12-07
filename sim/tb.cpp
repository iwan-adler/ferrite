// Verilator harness: loads a job, models DRAM, runs the kernel, writes memory back.
//
//   ferrite_sim job.txt
//
// job.txt holds `key value` lines: prog, mem_in, mem_out, trace (file paths),
// mem_words, latency, entry, nctaid, ntid, p0..p7. Stats are printed as JSON.
#include "Vferrite_gpu.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Resp { uint64_t t; int tag; uint32_t data[4]; };

static std::vector<uint32_t> read_words(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    std::vector<uint32_t> w(b.size() / 4);
    memcpy(w.data(), b.data(), w.size() * 4);
    return w;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: ferrite_sim job.txt\n"); return 2; }
    std::map<std::string, std::string> job;
    { std::ifstream f(argv[1]); std::string k, v; while (f >> k >> v) job[k] = v; }
    auto num = [&](const char* k, uint64_t d) { return job.count(k) ? std::stoull(job[k], nullptr, 0) : d; };

    std::vector<uint32_t> prog = read_words(job["prog"]);
    std::vector<uint32_t> mem = read_words(job["mem_in"]);
    mem.resize(num("mem_words", mem.size()), 0);
    uint64_t latency = num("latency", 20);
    uint64_t max_cycles = num("max_cycles", 20000000);
    FILE* trace = job.count("trace") ? fopen(job["trace"].c_str(), "w") : nullptr;

    Verilated::commandArgs(argc, argv);
    auto* g = new Vferrite_gpu;
    uint64_t cyc = 0;
    std::deque<Resp> q;
    auto tick = [&]() {
        // memory response for this cycle
        bool resp = !q.empty() && q.front().t <= cyc;
        g->mresp_valid = resp;
        if (resp) { g->mresp_tag = q.front().tag; for (int i = 0; i < 4; i++) g->mresp_data[i] = q.front().data[i]; }
        g->mreq_ready = 1;
        g->clk = 0; g->eval();
        bool req = g->mreq_valid && g->mreq_ready;
        Resp r{cyc + latency, (int)g->mreq_tag, {0, 0, 0, 0}};
        if (req) {
            uint64_t base = (uint64_t)g->mreq_line * 4;
            if (base + 4 > mem.size()) { fprintf(stderr, "address out of range: word %llu\n", (unsigned long long)base); exit(1); }
            for (int i = 0; i < 4; i++) r.data[i] = mem[base + i];
            for (int i = 0; i < 4; i++) if (g->mreq_wmask >> i & 1) {
                if (g->mreq_op == 1) mem[base + i] = g->mreq_wdata[i];
                else if (g->mreq_op == 2) mem[base + i] += g->mreq_wdata[i];
            }
        }
        if (trace && g->dbg_issue) {
            for (int c = 0; c < 16; c++) if (g->dbg_issue >> c & 1)
                fprintf(trace, "%llu %d %d\n", (unsigned long long)cyc, c, (int)(g->dbg_warp >> (4 * c) & 15));
        }
        g->clk = 1; g->eval();
        if (resp) q.pop_front();
        if (req) q.push_back(r);
        cyc++;
    };

    g->rst = 1; g->launch = 0; g->imem_we = 0;
    tick(); tick();
    g->rst = 0;
    for (size_t i = 0; i < prog.size(); i++) { g->imem_we = 1; g->imem_waddr = i; g->imem_wdata = prog[i]; tick(); }
    g->imem_we = 0;
    for (int i = 0; i < 8; i++) g->params[i] = (uint32_t)num(("p" + std::to_string(i)).c_str(), 0);
    g->entry = num("entry", 0);
    g->nctaid = num("nctaid", 1);
    g->ntid = num("ntid", 1);
    g->launch = 1; tick(); g->launch = 0;
    uint64_t start = cyc;
    while (!g->done && cyc - start < max_cycles) tick();
    bool timeout = !g->done;
    if (trace) fclose(trace);

    { std::ofstream f(job["mem_out"], std::ios::binary); f.write((const char*)mem.data(), mem.size() * 4); }
    printf("{\"cycles\": %u, \"issued\": %u, \"lane_ops\": %u, \"idle_cycles\": %u, \"mem_tx\": %u, "
           "\"smem_cycles\": %u, \"divergent\": %u, \"stack_overflow\": %d, \"timeout\": %d}\n",
           g->cycles, g->st_issued, g->st_lane_ops, g->st_idle_cycles, g->st_mem_tx, g->st_smem_cycles,
           g->st_divergent, (int)g->err, (int)timeout);
    delete g;
    return timeout ? 1 : 0;
}
