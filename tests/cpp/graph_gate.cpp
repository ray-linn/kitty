// graph_gate.cpp — host gate against twist's real kernel/fiber/graph_loader.
//
// Compile with the generated variant's ops header:
//   -DGATE_OPS_HEADER='"dense_llm/families/<variant>/<variant>_ops.h"'
//   -DGATE_NS=<variant> -DGATE_OPS=k<VP>Ops -DGATE_COUNT=k<VP>OpCount
// Modes:
//   parse <graph>         closure = generated variant closure  -> "OK" | "ERR <msg>"
//   parse-public <graph>  closure = public kSupportedOps only  -> "OK" | "ERR <msg>"
//   dump <graph>          parse + deterministic structural dump
#include <cstdio>
#include <cstring>
#include <string>

#include <kruntime/krt_op_id64.h>

#include GATE_OPS_HEADER
#include "fiber/graph_loader.h"
// A graph that declares config facts (dense_llm's 0006 param lines) is only
// parseable through the overload that carries the deployment's vocabulary.
#include "families/callgraph_params.h"

namespace {

using twist::fiber::ParsedGraph;

void dump_graph(const ParsedGraph& g) {
    std::printf("MODULE %u %s\n", g.module_domain, g.module_name.c_str());
    std::printf("TPLS %u\n", g.num_templates);
    for (std::uint32_t t = 0; t < g.num_templates; ++t) {
        const auto& tpl = g.templates[t];
        std::printf("T %u %u %u %u %u\n", t, tpl.num_nodes, tpl.num_edges,
                    tpl.entry_node, tpl.exit_node);
        for (std::uint32_t i = 0; i < tpl.num_nodes; ++i) {
            const auto& n = tpl.nodes[i];
            std::printf("N %u %u %016llx %u %u %u\n", t, n.node_id,
                        static_cast<unsigned long long>(n.op_id), n.payload_size,
                        static_cast<unsigned>(n.output_edge_count),
                        static_cast<unsigned>(n.predecessor_count));
        }
        for (std::uint32_t i = 0; i < tpl.num_edges; ++i)
            std::printf("E %u %u %u\n", t, tpl.edges[i].producer, tpl.edges[i].consumer);
        for (std::uint32_t i = 0; i < tpl.num_nodes; ++i) {
            const auto& n = tpl.nodes[i];
            const auto& words = g.bindings[t][n.node_id];
            if (words.empty())
                continue;
            std::printf("B %u %u", t, n.node_id);
            for (auto w : words)
                std::printf(" %u", w);
            std::printf("\n");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: graph_gate parse|parse-public|dump <graph>\n");
        return 2;
    }
    const std::string mode = argv[1];
    ParsedGraph g;
    std::string err;
    bool ok;
    if (mode == "parse-public") {
        ok = twist::fiber::GraphLoaderParse(argv[2], twist::dense::kSupportedOps,
                                            twist::dense::kSupportedOpCount,
                                            twist::dense::families::params::table(), g, err);
    } else {
        ok = twist::fiber::GraphLoaderParse(
            argv[2], twist::dense::families::GATE_NS::GATE_OPS,
            twist::dense::families::GATE_NS::GATE_COUNT,
            twist::dense::families::params::table(), g, err);
    }
    if (!ok) {
        std::printf("ERR %s\n", err.c_str());
        return 1;
    }
    if (mode == "dump") {
        dump_graph(g);
        return 0;
    }
    std::printf("OK\n");
    return 0;
}