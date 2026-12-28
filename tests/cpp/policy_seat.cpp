// policy_seat.cpp — vectors for twist's AttentionPolicy::seat_head_dim check.
//
// Intent: the head_dim a checkpoint derives from config.json is the only
// solver; a policy row may only accept it. These vectors pin both readings:
//   P1 seat 0 accepts any head_dim      (gqa, 128 and 256)
//   P2 seat 256 accepts 256             (head_dim_256 on a 256 checkpoint)
//   N1 seat 256 refuses 128             (the fork we are closing)
//   N2 the refusal names both numbers    (a message you can act on)
// Exit code 0 = all vectors behaved; 1 = a vector did not.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "dense_model_source.h"
#include "families/gqa/gqa_policy.h"
#include "families/head_dim_256/head_dim_256_policy.h"

namespace fam = twist::dense::families;
namespace src = twist::dense::client::dense_source_detail;

namespace {

int failures = 0;

void check(bool ok, const char* what)
{
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
    else     { std::printf("ok   %s\n", what); }
}

twist::dense::DenseGeom geom_with_head_dim(std::uint32_t head_dim)
{
    twist::dense::DenseGeom g{};
    g.head_dim = head_dim;
    return g;
}

std::string refusal(const fam::AttentionPolicy& p, const twist::dense::DenseGeom& g)
{
    try {
        src::verify_policy_seat(&p, g, "RigArch");
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

} // namespace

int main()
{
    check(refusal(fam::gqa::kPolicy, geom_with_head_dim(128)).empty(), "P1 gqa seat 0 accepts head_dim 128");
    check(refusal(fam::gqa::kPolicy, geom_with_head_dim(256)).empty(), "P1 gqa seat 0 accepts head_dim 256");
    check(refusal(fam::head_dim_256::kPolicy, geom_with_head_dim(256)).empty(), "P2 head_dim_256 accepts 256");

    const std::string n1 = refusal(fam::head_dim_256::kPolicy, geom_with_head_dim(128));
    check(!n1.empty(), "N1 head_dim_256 refuses head_dim 128");
    check(n1.find("256") != std::string::npos && n1.find("128") != std::string::npos,
          "N2 refusal names both head_dim values");
    if (!n1.empty()) std::printf("     message: %s\n", n1.c_str());

    return failures == 0 ? 0 : 1;
}
