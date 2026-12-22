// Compiled kernel for message passing on local relaxations of quantum
// ground-state energies (Lin, Rivera Cardoso, Bondesan, arXiv:2609.40336).
//
// A problem is a set of regions (clusters of qubits) and a set of messages.
// Each message joins a parent region to a child region contained in it and
// carries a Hermitian Lagrange multiplier supported on the child. One
// iteration diagonalises the effective Hamiltonian of every region and then
// updates every message from the two regions it joins. Both loops are
// independent across their items and run on a small thread pool.

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;
using cd = std::complex<double>;
using carray = py::array_t<cd, py::array::c_style | py::array::forcecast>;
using iarray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

namespace {

// Eigendecomposition of a Hermitian matrix by cyclic Jacobi rotations.
// `a` (n x n, row-major) is overwritten; on return `w` holds the eigenvalues
// in ascending order and column j of `v` the eigenvector of w[j].
//
// The matrix is first replaced by its Hermitian part and divided by its
// largest entry, so the thresholds below are relative and neither overflow nor
// underflow can end the sweeps early. Throws if an entry is not finite or the
// sweeps do not converge: a wrong spectrum would silently break the bound.
void eigh(cd *a, int n, double *w, cd *v) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) v[i * n + j] = (i == j) ? 1.0 : 0.0;

    double scale = 0.0;
    for (int i = 0; i < n; ++i) {
        a[i * n + i] = a[i * n + i].real();
        for (int j = i + 1; j < n; ++j) {
            const cd mean = 0.5 * (a[i * n + j] + std::conj(a[j * n + i]));
            a[i * n + j] = mean;
            a[j * n + i] = std::conj(mean);
        }
    }
    for (int k = 0; k < n * n; ++k) {
        const double re = std::abs(a[k].real()), im = std::abs(a[k].imag());
        if (!std::isfinite(re) || !std::isfinite(im))
            throw std::runtime_error("matrix entries must be finite");
        scale = std::max({scale, re, im});
    }
    if (scale == 0.0) {
        for (int i = 0; i < n; ++i) w[i] = 0.0;
        return;
    }
    const double inverse_scale = 1.0 / scale;
    for (int k = 0; k < n * n; ++k) a[k] *= inverse_scale;

    bool converged = false;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += std::norm(a[i * n + i]);
            for (int j = i + 1; j < n; ++j) off += std::norm(a[i * n + j]);
        }
        if (off <= 1e-32 * (diag + off)) {
            converged = true;
            break;
        }

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const cd x = a[p * n + q];
                const double ax = std::sqrt(std::norm(x));
                if (ax < 1e-150) continue;  // entries are at most one in size here
                const double app = a[p * n + p].real(), aqq = a[q * n + q].real();
                // In the basis (e_p, conj(phase) e_q) the 2x2 block is real.
                const cd wq = std::conj(x) / ax;
                const double tau = (aqq - app) / (2.0 * ax);
                const double t =
                    (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                const cd swq = s * wq, cwq = c * wq;
                // A <- A J, V <- V J, with J[:,p] = c e_p - s wq e_q and
                // J[:,q] = s e_p + c wq e_q.
                for (int i = 0; i < n; ++i) {
                    const cd aip = a[i * n + p], aiq = a[i * n + q];
                    a[i * n + p] = c * aip - swq * aiq;
                    a[i * n + q] = s * aip + cwq * aiq;
                    const cd vip = v[i * n + p], viq = v[i * n + q];
                    v[i * n + p] = c * vip - swq * viq;
                    v[i * n + q] = s * vip + cwq * viq;
                }
                // A <- J^dagger A
                const cd swqc = std::conj(swq), cwqc = std::conj(cwq);
                for (int j = 0; j < n; ++j) {
                    const cd apj = a[p * n + j], aqj = a[q * n + j];
                    a[p * n + j] = c * apj - swqc * aqj;
                    a[q * n + j] = s * apj + cwqc * aqj;
                }
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                a[p * n + p] = a[p * n + p].real();
                a[q * n + q] = a[q * n + q].real();
            }
        }
    }

    if (!converged) throw std::runtime_error("eigensolver did not converge");

    // Selection sort of the eigenpairs into ascending order; n is small.
    for (int i = 0; i < n; ++i) w[i] = a[i * n + i].real() * scale;
    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        for (int j = i + 1; j < n; ++j)
            if (w[j] < w[k]) k = j;
        if (k != i) {
            std::swap(w[i], w[k]);
            for (int r = 0; r < n; ++r) std::swap(v[r * n + i], v[r * n + k]);
        }
    }
}

// A fixed set of worker threads that run one function over a range.
class Pool {
  public:
    // Never more threads than the machine has cores, whatever is asked for:
    // an unbounded request can exhaust the operating system's thread limit.
    static int clamp(long long n) {
        const long long cores = std::max(1u, std::thread::hardware_concurrency());
        return static_cast<int>(std::min(std::max(1LL, n), std::min(cores, 64LL)));
    }
    explicit Pool(int n) : n_(clamp(n)) {
        for (int t = 1; t < n_; ++t) workers_.emplace_back([this, t] { loop(t); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            ++generation_;
        }
        start_.notify_all();
        for (auto &w : workers_) w.join();
    }
    int size() const { return n_; }

    // Calls fn(thread, begin, end) with [0, count) split into contiguous chunks.
    void run(std::size_t count, const std::function<void(int, std::size_t, std::size_t)> &fn) {
        // Waking the workers costs more than a short loop.
        if (n_ == 1 || count < kMinParallel) {
            fn(0, 0, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            fn_ = &fn;
            count_ = count;
            pending_ = n_ - 1;
            ++generation_;
        }
        start_.notify_all();
        try {
            fn(0, 0, chunk_end(0));
        } catch (...) {
            std::lock_guard<std::mutex> lock(m_);
            if (!error_) error_ = std::current_exception();
        }
        // Always wait: the workers use `fn`, which lives on this stack frame.
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
        if (error_) {
            std::exception_ptr error = error_;
            error_ = nullptr;
            std::rethrow_exception(error);
        }
    }

  private:
    static constexpr std::size_t kMinParallel = 512;
    std::size_t chunk_end(int t) const { return count_ * (t + 1) / n_; }
    void loop(int t) {
        std::size_t seen = 0;
        for (;;) {
            const std::function<void(int, std::size_t, std::size_t)> *fn;
            {
                std::unique_lock<std::mutex> lock(m_);
                start_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                if (stop_) return;
                fn = fn_;
            }
            std::exception_ptr error;
            try {
                (*fn)(t, chunk_end(t - 1), chunk_end(t));
            } catch (...) {
                error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                if (error && !error_) error_ = error;
                --pending_;
            }
            done_.notify_one();
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable start_, done_;
    const std::function<void(int, std::size_t, std::size_t)> *fn_ = nullptr;
    std::size_t count_ = 0, generation_ = 0;
    int pending_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

struct Region {
    int dim = 0;
    std::size_t off = 0;        // offset of its dim x dim block
    std::vector<int> down, up;  // messages to children, messages from parents
};

struct Message {
    int parent = 0, child = 0;
    int cdim = 0, nrest = 0;
    std::size_t off = 0;            // offset of its cdim x cdim block
    std::vector<std::int32_t> idx;  // idx[c * nrest + r]: parent basis index
};

enum class Method { ConstantStep, ConstantLength, Diminishing, Momentum, Smooth };

Method parse_method(const std::string &name) {
    if (name == "1") return Method::ConstantStep;
    if (name == "2") return Method::ConstantLength;
    if (name == "3") return Method::Diminishing;
    if (name == "momentum") return Method::Momentum;
    if (name == "smooth") return Method::Smooth;
    throw std::invalid_argument("unknown method: " + name);
}

class Core {
  public:
    Core(const std::vector<int> &dims, const carray &potentials,
         const std::vector<int> &parents, const std::vector<int> &children,
         const std::vector<iarray> &index_maps) {
        std::size_t off = 0;
        for (int d : dims) {
            Region r;
            r.dim = d;
            r.off = off;
            off += static_cast<std::size_t>(d) * d;
            max_dim_ = std::max(max_dim_, d);
            regions_.push_back(std::move(r));
        }
        region_size_ = off;
        if (static_cast<std::size_t>(potentials.size()) != region_size_)
            throw std::invalid_argument("potentials have the wrong total size");
        h_.assign(potentials.data(), potentials.data() + region_size_);

        if (parents.size() != children.size() || parents.size() != index_maps.size())
            throw std::invalid_argument("message arrays differ in length");
        off = 0;
        for (std::size_t m = 0; m < parents.size(); ++m) {
            Message msg;
            msg.parent = parents[m];
            msg.child = children[m];
            if (msg.parent < 0 || msg.parent >= static_cast<int>(regions_.size()) ||
                msg.child < 0 || msg.child >= static_cast<int>(regions_.size()))
                throw std::invalid_argument("message refers to an unknown region");
            const int pdim = regions_[msg.parent].dim;
            msg.cdim = regions_[msg.child].dim;
            if (msg.cdim >= pdim || pdim % msg.cdim != 0)
                throw std::invalid_argument("child region must be smaller than its parent");
            msg.nrest = pdim / msg.cdim;
            const auto &map = index_maps[m];
            if (map.size() != pdim) throw std::invalid_argument("index map has the wrong size");
            std::vector<char> seen(pdim, 0);
            msg.idx.resize(pdim);
            for (int k = 0; k < pdim; ++k) {
                const std::int64_t value = map.data()[k];
                if (value < 0 || value >= pdim || seen[value])
                    throw std::invalid_argument("index map is not a permutation");
                seen[value] = 1;
                msg.idx[k] = static_cast<std::int32_t>(value);
            }
            msg.off = off;
            off += static_cast<std::size_t>(msg.cdim) * msg.cdim;
            regions_[msg.parent].down.push_back(static_cast<int>(m));
            regions_[msg.child].up.push_back(static_cast<int>(m));
            messages_.push_back(std::move(msg));
        }
        message_size_ = off;
    }

    std::size_t region_size() const { return region_size_; }
    std::size_t message_size() const { return message_size_; }

    // Value of the dual function, its gradient and the region states at `nu`.
    // beta <= 0 gives the plain dual (ground-state projectors); beta > 0 the
    // entropy-smoothed dual (Gibbs states).
    py::tuple evaluate(const carray &nu, double beta, int threads) {
        check_message_array(nu);
        std::vector<cd> x(nu.data(), nu.data() + message_size_);
        std::vector<cd> mu(region_size_), grad(message_size_);
        std::vector<double> val(regions_.size()), lam(regions_.size());
        {
            py::gil_scoped_release release;
            Pool pool(threads);
            region_phase(pool, x.data(), beta, mu.data(), val.data(), lam.data());
            pool.run(messages_.size(), [&](int, std::size_t b, std::size_t e) {
                for (std::size_t m = b; m < e; ++m) gradient(m, mu.data(), grad.data() + messages_[m].off);
            });
        }
        return py::make_tuple(sum(val), sum(lam), to_numpy(mu), to_numpy(grad));
    }

    py::dict solve(const std::string &method_name, int num_iters, double step_size,
                   double momentum_coeff, double momentum_exp, double beta, double lipschitz,
                   py::object stop_tol, int stop_patience, const carray &init, int threads,
                   bool warm_start) {
        const Method method = parse_method(method_name);
        check_message_array(init);
        if (method == Method::Smooth && !(beta > 0 && lipschitz > 0))
            throw std::invalid_argument("the smooth method needs beta > 0 and lipschitz > 0");
        const bool use_stop = !stop_tol.is_none();
        const double tol = use_stop ? stop_tol.cast<double>() : 0.0;

        std::vector<cd> nu(init.data(), init.data() + message_size_);
        std::vector<cd> zeta, eta, vel;
        if (method == Method::Smooth) {
            zeta = nu;
            eta.resize(message_size_);
        }
        if (method == Method::Momentum) vel.assign(message_size_, 0.0);
        std::vector<cd> mu(region_size_), best_mu(region_size_), best_point(nu);
        std::vector<cd> basis(warm_start ? region_size_ : 0);
        cd *basis_ptr = warm_start ? basis.data() : nullptr;
        std::vector<double> val(regions_.size()), lam(regions_.size());
        std::vector<double> dual_vals, bounds;
        dual_vals.reserve(std::max(num_iters, 1));
        bounds.reserve(std::max(num_iters, 1));
        double best_dual = 0, best_bound = 0;
        int best_iter = 0, bound_iter = 0;
        bool stopped_early = false;
        {
            py::gil_scoped_release release;
            Pool pool(threads);

            region_phase(pool, nu.data(), 0.0, mu.data(), val.data(), lam.data(), basis_ptr, false);
            best_dual = best_bound = sum(val);
            dual_vals.push_back(best_dual);
            bounds.push_back(best_bound);
            best_mu = mu;

            double theta = 1.0;
            for (int i = 1; i < num_iters; ++i) {
                const cd *x = nu.data();
                if (method == Method::Smooth) {
                    pool.run(message_size_, [&](int, std::size_t b, std::size_t e) {
                        for (std::size_t k = b; k < e; ++k)
                            eta[k] = (1.0 - theta) * nu[k] + theta * zeta[k];
                    });
                    x = eta.data();
                }
                // A fresh decomposition every so often stops rounding errors
                // from building up in the stored bases.
                region_phase(pool, x, method == Method::Smooth ? beta : 0.0, mu.data(),
                             val.data(), lam.data(), basis_ptr, i % kRefresh != 0);
                const double dual = sum(val), bound = sum(lam);

                // The bound is valid at the point where it was evaluated, so
                // keep that point before the multipliers move.
                if (bound > best_bound) {
                    best_bound = bound;
                    bound_iter = i;
                    std::memcpy(best_point.data(), x, sizeof(cd) * message_size_);
                    best_mu = mu;
                }
                if (dual > best_dual) {
                    best_dual = dual;
                    best_iter = i;
                }

                pool.run(messages_.size(), [&](int, std::size_t b, std::size_t e) {
                    cd g[kMaxChild * kMaxChild];
                    std::vector<cd> big;
                    for (std::size_t m = b; m < e; ++m) {
                        const Message &msg = messages_[m];
                        const std::size_t size = static_cast<std::size_t>(msg.cdim) * msg.cdim;
                        cd *gm = g;
                        if (size > kMaxChild * kMaxChild) {
                            big.resize(size);
                            gm = big.data();
                        }
                        gradient(m, mu.data(), gm);
                        cd *n = nu.data() + msg.off;
                        switch (method) {
                        case Method::ConstantStep:
                            for (std::size_t k = 0; k < size; ++k) n[k] += step_size * gm[k];
                            break;
                        case Method::ConstantLength: {
                            double norm = 0;
                            for (std::size_t k = 0; k < size; ++k) norm += std::norm(gm[k]);
                            norm = std::sqrt(norm);
                            if (norm > 1e-10)
                                for (std::size_t k = 0; k < size; ++k)
                                    n[k] += (step_size / norm) * gm[k];
                            break;
                        }
                        case Method::Diminishing:
                            for (std::size_t k = 0; k < size; ++k) n[k] += (step_size / i) * gm[k];
                            break;
                        case Method::Momentum: {
                            const double a = step_size / std::pow(static_cast<double>(i), momentum_exp);
                            cd *v = vel.data() + msg.off;
                            for (std::size_t k = 0; k < size; ++k) {
                                const cd next = n[k] + a * gm[k] + momentum_coeff * v[k];
                                v[k] = next - n[k];
                                n[k] = next;
                            }
                            break;
                        }
                        case Method::Smooth: {
                            const double a = 1.0 / (theta * lipschitz);
                            cd *z = zeta.data() + msg.off;
                            for (std::size_t k = 0; k < size; ++k) {
                                z[k] += a * gm[k];
                                n[k] = (1.0 - theta) * n[k] + theta * z[k];
                            }
                            break;
                        }
                        }
                    }
                });
                if (method == Method::Smooth) {
                    const double t2 = theta * theta;
                    theta = (std::sqrt(t2 * t2 + 4.0 * t2) - t2) / 2.0;
                }

                dual_vals.push_back(dual);
                bounds.push_back(bound);

                if (use_stop && i >= stop_patience) {
                    // Stop once the tracked objective has moved by less than
                    // `tol` over the last `stop_patience` iterations.
                    double highest = dual, lowest = dual;
                    for (int k = i - stop_patience; k < i; ++k) {
                        highest = std::max(highest, dual_vals[k]);
                        lowest = std::min(lowest, dual_vals[k]);
                    }
                    if (highest - lowest < tol) {
                        stopped_early = true;
                        break;
                    }
                }
                if ((i & 255) == 0) {
                    py::gil_scoped_acquire acquire;
                    if (PyErr_CheckSignals() != 0) throw py::error_already_set();
                }
            }
        }

        py::dict out;
        out["best_dual"] = best_dual;
        out["best_iter"] = best_iter;
        out["dual_vals"] = py::array_t<double>(dual_vals.size(), dual_vals.data());
        out["lower_bound"] = best_bound;
        out["lower_bound_iter"] = bound_iter;
        out["lower_bounds"] = py::array_t<double>(bounds.size(), bounds.data());
        out["multipliers"] = to_numpy(best_point);
        out["states"] = to_numpy(best_mu);
        out["final_multipliers"] = to_numpy(nu);
        out["stopped_early"] = stopped_early;
        return out;
    }

  private:
    static constexpr std::size_t kMaxChild = 16;
    static constexpr int kRefresh = 64;

    void check_message_array(const carray &a) const {
        if (static_cast<std::size_t>(a.size()) != message_size_)
            throw std::invalid_argument("multipliers have the wrong total size");
    }

    static double sum(const std::vector<double> &v) {
        double s = 0;
        for (double x : v) s += x;
        return s;
    }

    static carray to_numpy(const std::vector<cd> &v) { return carray(v.size(), v.data()); }

    // Effective Hamiltonian, eigendecomposition and state of every region.
    //
    // `basis`, if given, holds the eigenvectors of every region from the last
    // call and receives the new ones. With `warm` the matrix is first rotated
    // into that basis, where it is nearly diagonal when the multipliers have
    // moved little, so the Jacobi sweeps converge in one or two passes.
    void region_phase(Pool &pool, const cd *x, double beta, cd *mu, double *val, double *lam,
                      cd *basis = nullptr, bool warm = false) {
        pool.run(regions_.size(), [&](int, std::size_t b, std::size_t e) {
            const std::size_t d2 = static_cast<std::size_t>(max_dim_) * max_dim_;
            std::vector<cd> a(d2), v(d2), tmp(d2), rot(d2);
            std::vector<double> w(max_dim_), weight(max_dim_);
            for (std::size_t r = b; r < e; ++r) {
                const Region &reg = regions_[r];
                const int n = reg.dim;
                std::memcpy(a.data(), h_.data() + reg.off, sizeof(cd) * n * n);
                for (int m : reg.down) {
                    const Message &msg = messages_[m];
                    const cd *nu = x + msg.off;
                    const std::int32_t *idx = msg.idx.data();
                    for (int ca = 0; ca < msg.cdim; ++ca)
                        for (int cb = 0; cb < msg.cdim; ++cb) {
                            const cd value = nu[ca * msg.cdim + cb];
                            for (int rest = 0; rest < msg.nrest; ++rest)
                                a[idx[ca * msg.nrest + rest] * n + idx[cb * msg.nrest + rest]] -= value;
                        }
                }
                for (int m : reg.up) {
                    const cd *nu = x + messages_[m].off;
                    for (int k = 0; k < n * n; ++k) a[k] += nu[k];
                }
                if (basis != nullptr && warm) {
                    const cd *q = basis + reg.off;
                    // a <- q^dagger a q
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) {
                            cd s = 0;
                            for (int k = 0; k < n; ++k) s += a[i * n + k] * q[k * n + j];
                            tmp[i * n + j] = s;
                        }
                    for (int i = 0; i < n; ++i)
                        for (int j = i; j < n; ++j) {
                            cd s = 0;
                            for (int k = 0; k < n; ++k) s += std::conj(q[k * n + i]) * tmp[k * n + j];
                            a[i * n + j] = s;
                            a[j * n + i] = std::conj(s);
                        }
                    for (int i = 0; i < n; ++i) a[i * n + i] = a[i * n + i].real();
                    eigh(a.data(), n, w.data(), rot.data());
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) {
                            cd s = 0;
                            for (int k = 0; k < n; ++k) s += q[i * n + k] * rot[k * n + j];
                            v[i * n + j] = s;
                        }
                } else {
                    eigh(a.data(), n, w.data(), v.data());
                }
                if (basis != nullptr) std::memcpy(basis + reg.off, v.data(), sizeof(cd) * n * n);

                cd *out = mu + reg.off;
                lam[r] = w[0];
                if (beta > 0) {
                    double z = 0;
                    for (int k = 0; k < n; ++k) {
                        weight[k] = std::exp(-beta * (w[k] - w[0]));
                        z += weight[k];
                    }
                    for (int i = 0; i < n; ++i)
                        for (int j = i; j < n; ++j) {
                            cd s = 0;
                            for (int k = 0; k < n; ++k)
                                s += v[i * n + k] * (weight[k] / z) * std::conj(v[j * n + k]);
                            out[i * n + j] = s;
                            out[j * n + i] = std::conj(s);
                        }
                    for (int i = 0; i < n; ++i) out[i * n + i] = out[i * n + i].real();
                    val[r] = w[0] - std::log(z) / beta;
                } else {
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) out[i * n + j] = v[i * n] * std::conj(v[j * n]);
                    val[r] = w[0];
                }
            }
        });
    }

    // State of the child minus the partial trace of the state of the parent.
    void gradient(std::size_t m, const cd *mu, cd *g) const {
        const Message &msg = messages_[m];
        const cd *child = mu + regions_[msg.child].off;
        const cd *parent = mu + regions_[msg.parent].off;
        const int pdim = regions_[msg.parent].dim;
        const std::int32_t *idx = msg.idx.data();
        for (int ca = 0; ca < msg.cdim; ++ca)
            for (int cb = 0; cb < msg.cdim; ++cb) {
                cd s = 0;
                for (int rest = 0; rest < msg.nrest; ++rest)
                    s += parent[idx[ca * msg.nrest + rest] * pdim + idx[cb * msg.nrest + rest]];
                g[ca * msg.cdim + cb] = child[ca * msg.cdim + cb] - s;
            }
    }

    std::vector<Region> regions_;
    std::vector<Message> messages_;
    std::vector<cd> h_;
    std::size_t region_size_ = 0, message_size_ = 0;
    int max_dim_ = 1;
};

py::tuple eigh_py(const carray &matrix) {
    if (matrix.ndim() != 2 || matrix.shape(0) != matrix.shape(1))
        throw std::invalid_argument("expected a square matrix");
    const int n = static_cast<int>(matrix.shape(0));
    std::vector<cd> a(matrix.data(), matrix.data() + n * n), v(n * n);
    std::vector<double> w(n);
    eigh(a.data(), n, w.data(), v.data());
    carray vectors({n, n});
    std::memcpy(vectors.mutable_data(), v.data(), sizeof(cd) * n * n);
    return py::make_tuple(py::array_t<double>(n, w.data()), vectors);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Compiled kernel of gsemp.";
    m.def("effective_threads", [](long long n) { return Pool::clamp(n); },
          "Number of threads actually used when `n` are requested.");
    m.def("eigh", &eigh_py, "Eigendecomposition of a Hermitian matrix (cyclic Jacobi).");
    py::class_<Core>(m, "Core")
        .def(py::init<const std::vector<int> &, const carray &, const std::vector<int> &,
                      const std::vector<int> &, const std::vector<iarray> &>())
        .def_property_readonly("region_size", &Core::region_size)
        .def_property_readonly("message_size", &Core::message_size)
        .def("evaluate", &Core::evaluate)
        .def("solve", &Core::solve);
}
