#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using Bits = uint32_t;

struct Filter {
    Bits pass = 0;
    Bits fail = 0;
};

static Bits low(Bits set) { return set & (0U - set); }
static int position(Bits bit) { return __builtin_ctz(bit); }

class Optimizer {
    const Bits *pairs;
    int count, higher;
    Bits plan, wins, fails;
    const double *prob, *fail_prob;
    int mode;
    std::vector<Filter> order;
    std::vector<double> weight;
    std::vector<double> suffix;
    Filter best;
    double objective = std::numeric_limits<double>::infinity();
    uint64_t scans = 0, leaves = 0, cuts = 0;
    Bits absent, truth, failed, deferred, pending;
    double release;

    double mass(Bits bits) const {
        double value = 0;
        for (; bits; bits &= bits-1) value += prob[position(bits)];
        return value;
    }

    double final_cost(Bits positive, Bits negative) const {
        if (!(positive | negative)) return 0;
        if (mode == 0) return release;
        const double commands = mode == 1 ? 1 : __builtin_popcount(positive | negative);
        return commands + mass(positive & ~plan) + __builtin_popcount(positive & truth)
                        + __builtin_popcount(negative & failed);
    }

    double scan(int index, Bits ready, Bits open, Bits singles, Bits positive, Bits negative) {
        const int limit = absent || pending ? count : higher;
        for (; index < limit; ++index) {
            const Bits edge = pairs[index];
            if (edge & ~(ready | open | deferred)) continue;
            if (!absent && index >= higher && !(pending & ~edge)) continue;
            if (edge & open) {
                const Bits bit = low(edge & open);
                const double chance = prob[position(bit)];
                if (chance == 0) return scan(index+1, ready, open ^ bit, singles, positive, negative);
                if (chance == 1) return scan(index, ready | bit, open ^ bit, singles, positive, negative);
                return chance * scan(index, ready | bit, open ^ bit, singles, positive, negative)
                     + (1-chance) * scan(index+1, ready, open ^ bit, singles, positive, negative);
            }
            negative |= pending & ~edge;
            const Bits missing = edge & deferred;
            if (!missing) break;
            if (!(missing & singles)) positive |= missing;
            if (!(missing & (missing-1))) singles |= missing;
            if (mode == 0 && (positive || negative)) break;
        }
        ++leaves;
        return final_cost(positive, negative);
    }

    double terminal(Filter late) {
        if (!(late.pass | late.fail)) return 0;
        ++scans;
        double result = 0;
        truth = plan;
        for (;;) {
            failed = plan ^ truth;
            for (;;) {
                double chance = 1;
                for (Bits rest = plan; rest; rest &= rest-1) {
                    const int site = position(rest);
                    const double value = prob[site];
                    const double negative = fail_prob ? fail_prob[site] : 1-value;
                    chance *= (truth & low(rest)) ? value : (failed & low(rest)) ? negative
                                             : std::max(0.0,1-value-negative);
                }
                const Bits received = truth & wins & ~late.pass;
                absent = fails & ~late.fail & failed;
                pending = absent ? 0 : late.fail & ~received;
                deferred = late.pass & ~absent;
                release = 1 + mass(late.pass & ~plan) + __builtin_popcount(late.pass & truth)
                            + __builtin_popcount(late.fail & failed);
                if (chance) result += chance * scan(0,received,wins & ~late.pass & ~plan,0,0,0);
                if (!fail_prob || !failed) break;
                failed = (failed-1) & (plan ^ truth);
            }
            if (!truth) break;
            truth = (truth-1) & plan;
        }
        return result;
    }

    void offer(Filter late, double score) {
        if (score < objective-1e-11) {
            best = late;
            objective = score;
        }
    }

    void search(int index, Filter late, double fixed, double bound) {
        if (fixed + bound >= objective-1e-11) {
            ++cuts;
            return;
        }
        offer(late, fixed + suffix[index] + bound);
        for (int next = index; next < int(order.size()); ++next) {
            Filter child{late.pass | order[next].pass, late.fail | order[next].fail};
            search(next+1,child,fixed,terminal(child));
            fixed += weight[next];
            if (fixed + bound >= objective-1e-11) break;
        }
    }

    double initial(Filter early) const {
        if (fail_prob) {
            double cost = mass(early.pass);
            for (Bits rest = early.fail; rest; rest &= rest-1) cost += fail_prob[position(rest)];
            return cost;
        }
        return mass(early.pass) + __builtin_popcount(early.fail) - mass(early.fail);
    }

public:
    Optimizer(const Bits *edges, int size, int longer, Bits reservation, Bits positive, Bits negative,
              const double *forecast, const double *blocked, int channel)
        : pairs(edges), count(size), higher(longer), plan(reservation), wins(positive), fails(negative),
          prob(forecast), fail_prob(blocked), mode(channel) {}

    double evaluate(Filter early) {
        return initial(early) + terminal({wins ^ early.pass, fails ^ early.fail});
    }

    void optimize(bool grouped, double *out) {
        Bits outside = 0;
        for (int index=0; index<higher; ++index) outside |= pairs[index] & ~plan;
        Filter guard{outside & wins, fails};
        if (grouped) guard.pass |= fails & wins;
        offer({0,0},initial({wins,fails}));
        offer({wins ^ guard.pass, fails ^ guard.fail}, evaluate(guard));
        if (!grouped) offer({0,fails},evaluate({wins,0}));
        for (Bits rest=wins|fails; rest; rest &= rest-1) {
            const Bits site = low(rest);
            if (grouped) order.push_back({wins & site, fails & site});
            else {
                if (site & wins) order.push_back({site,0});
                if (site & fails) order.push_back({0,site});
            }
        }
        std::stable_sort(order.begin(),order.end(),[this](Filter left, Filter right){
            return initial(left) > initial(right);
        });
        suffix.resize(order.size()+1);
        for (auto item : order) weight.push_back(initial(item));
        for (int index=int(order.size())-1; index>=0; --index) suffix[index] = suffix[index+1]+weight[index];
        search(0,{0,0},0,0);
        out[0] = wins ^ best.pass;
        out[1] = fails ^ best.fail;
        out[2] = objective;
        out[3] = scans;
        out[4] = leaves;
        out[5] = cuts;
    }
};

extern "C" void solve_split(const Bits *edges, int size, int longer, Bits reservation, Bits wins, Bits fails,
                            const double *forecast, int width, int mode, int grouped, double *out) {
    Optimizer solver(edges,size,longer,reservation,wins,fails,forecast,width ? forecast+width : nullptr,mode);
    if (grouped < 0) out[2] = solver.evaluate({Bits(out[0]),Bits(out[1])});
    else solver.optimize(grouped != 0,out);
}
