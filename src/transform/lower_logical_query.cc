/*!
 * \file lower_logical_query.cc
 * \brief Lower shared/fragment tl.any_of and tl.all_of queries through the
 *        common ReduceOp infrastructure when converged, with a logical
 *        element-wise serial fallback for shared queries in divergent or
 *        non-warp-aligned contexts.
 */

#include "op/builtin.h"
#include "op/utils.h"
#include "runtime/thread_storage_scope.h"
#include "support/check.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/cast.h>
#include <tvm/target/target.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using BufferSet = std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>;
using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

enum class LogicalQueryKind { kAny, kAll };

std::optional<LogicalQueryKind> MatchLogicalQueryOp(const ObjectRef &op) {
  if (op.same_as(Op::Get("tl.any_of"))) {
    return LogicalQueryKind::kAny;
  }
  if (op.same_as(Op::Get("tl.all_of"))) {
    return LogicalQueryKind::kAll;
  }
  return std::nullopt;
}

bool IsPowerOfTwo(int64_t value) {
  return value > 0 && (value & (value - 1)) == 0;
}

bool IsSupportedLogicalReduceDType(DataType dtype) {
  return dtype.is_scalar() &&
         (dtype.is_bool() || dtype.is_int() || dtype.is_uint() ||
          dtype.is_float16() || dtype == DataType::Float(32) ||
          dtype == DataType::Float(64) || dtype.is_bfloat16());
}

PrimExpr MakeTruthValue(const PrimExpr &value) {
  if (value->dtype == DataType::Bool()) {
    return value;
  }
  PrimExpr nonzero = value != make_zero(value->dtype);
  if (value->dtype.is_float() || value->dtype.is_bfloat16()) {
    return Or(nonzero, Call(DataType::Bool(), builtin::isnan(), {value}));
  }
  return nonzero;
}

PrimExpr MakeRegionCall(const BufferRegion &region, int access_mask) {
  Array<PrimExpr> mins;
  Array<PrimExpr> args;
  mins.reserve(region->region.size());
  args.reserve(region->region.size() + 2);
  for (const Range &r : region->region) {
    mins.push_back(r->min);
  }
  args.push_back(BufferLoad(region->buffer, mins));
  args.push_back(IntImm(DataType::Int(32), access_mask));
  for (const Range &r : region->region) {
    args.push_back(r->extent);
  }
  return Call(DataType::Handle(), tl::region(), args);
}

BufferRegion MakeFullRegion(const Buffer &buffer) {
  Array<Range> ranges;
  ranges.reserve(buffer->shape.size());
  for (const PrimExpr &extent : buffer->shape) {
    ranges.push_back(Range::FromMinExtent(make_zero(extent->dtype), extent));
  }
  return BufferRegion(buffer, ranges);
}

class NonUniformAccessFinder : public ExprVisitor {
public:
  NonUniformAccessFinder(const BufferSet &uniform_buffers,
                         const VarSet &non_uniform_vars)
      : uniform_buffers_(uniform_buffers),
        non_uniform_vars_(non_uniform_vars) {}

  bool HasNonUniformAccess(const PrimExpr &expr) {
    found_ = false;
    VisitExpr(expr);
    return found_;
  }

private:
  void VisitExpr_(const VarNode *op) final {
    if (found_) {
      return;
    }
    if (non_uniform_vars_.count(GetRef<Var>(op)) > 0) {
      found_ = true;
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (found_) {
      return;
    }
    Buffer buffer = op->buffer;
    if (uniform_buffers_.count(buffer) > 0) {
      ExprVisitor::VisitExpr_(op);
      return;
    }
    runtime::StorageScope scope = runtime::StorageScope::Create(buffer.scope());
    switch (scope.rank) {
    case runtime::StorageRank::kGlobal:
    case runtime::StorageRank::kShared:
    case runtime::StorageRank::kTexture:
      ExprVisitor::VisitExpr_(op);
      return;
    case runtime::StorageRank::kWarp:
    case runtime::StorageRank::kLocal:
    case runtime::StorageRank::kWMMAMatrixA:
    case runtime::StorageRank::kWMMAMatrixB:
    case runtime::StorageRank::kWMMAAccumulator:
    case runtime::StorageRank::kMMAMatrixA:
    case runtime::StorageRank::kMMAMatrixB:
    case runtime::StorageRank::kMMAMatrixC:
    case runtime::StorageRank::kMetalSimdGroup:
    case runtime::StorageRank::kAMXTMM:
      found_ = true;
      return;
    }
    // Unknown or newly added storage ranks: assume thread-private.
    found_ = true;
  }

  const BufferSet &uniform_buffers_;
  const VarSet &non_uniform_vars_;
  bool found_{false};
};

class LogicalQueryLowerer : public StmtExprMutator {
public:
  explicit LogicalQueryLowerer(int64_t warp_size) : warp_size_(warp_size) {}

  static PrimFunc Lower(PrimFunc func, int64_t warp_size) {
    if (!func.defined() || !func->body.defined()) {
      return func;
    }
    LogicalQueryLowerer lowerer(warp_size);
    func.CopyOnWrite()->body = lowerer(std::move(func->body));
    return func;
  }

private:
  PrimExpr ExpandBindings(PrimExpr expr) const {
    if (var_bindings_.empty()) {
      return expr;
    }
    Map<Var, PrimExpr> sub_map;
    for (const auto &[var, value] : var_bindings_) {
      sub_map.Set(var, value);
    }
    // Expand transitively up to a bounded depth to avoid pathological loops.
    for (size_t step = 0; step < var_bindings_.size(); ++step) {
      PrimExpr next = Substitute(expr, sub_map);
      if (next.same_as(expr)) {
        break;
      }
      expr = std::move(next);
    }
    return expr;
  }

  bool IsBlockUniformExpr(const PrimExpr &raw_expr) const {
    PrimExpr expr = ExpandBindings(raw_expr);
    NonUniformAccessFinder finder(uniform_buffers_, non_uniform_vars_);
    if (finder.HasNonUniformAccess(expr)) {
      return false;
    }
    if (env_threads_.empty()) {
      return true;
    }

    Map<Var, PrimExpr> thread_one;
    Map<Var, PrimExpr> thread_two;
    arith::Analyzer analyzer;
    for (const IterVar &thread : env_threads_) {
      Var one(thread->var->name_hint + "_t1", thread->var->dtype);
      Var two(thread->var->name_hint + "_t2", thread->var->dtype);
      thread_one.Set(thread->var, one);
      thread_two.Set(thread->var, two);
      analyzer.Bind(one, thread->dom);
      analyzer.Bind(two, thread->dom);
    }

    PrimExpr expr_one = Substitute(expr, thread_one);
    PrimExpr expr_two = Substitute(expr, thread_two);
    if (expr->dtype == DataType::Bool()) {
      PrimExpr agree =
          Or(And(expr_one, expr_two), And(Not(expr_one), Not(expr_two)));
      return analyzer.CanProve(agree);
    }
    return analyzer.CanProveEqual(expr_one, expr_two);
  }

  bool IsBlockWarpAlignedPowerOfTwo() const {
    if (warp_size_ <= 0 || env_threads_.empty()) {
      return false;
    }
    int64_t total_threads = 1;
    arith::Analyzer analyzer;
    for (const IterVar &thread : env_threads_) {
      PrimExpr extent = analyzer.Simplify(thread->dom->extent);
      const auto *imm = extent.as<IntImmNode>();
      if (imm == nullptr || imm->value <= 0) {
        return false;
      }
      total_threads *= imm->value;
    }
    return IsPowerOfTwo(total_threads) && (total_threads % warp_size_ == 0);
  }

  bool CanUseCollectiveReduce(const BufferRegion &region,
                              std::string *reason = nullptr) const {
    if (!is_block_uniform_ || !expr_uniform_) {
      if (reason) {
        *reason = "call site is inside divergent control flow";
      }
      return false;
    }
    if (!IsBlockWarpAlignedPowerOfTwo()) {
      if (reason) {
        *reason = "CTA thread extent is not a warp-aligned power of two";
      }
      return false;
    }
    Buffer buffer = region->buffer;
    if (!IsSupportedLogicalReduceDType(buffer->dtype)) {
      if (reason) {
        *reason = "unsupported buffer dtype for collective logical reduction";
      }
      return false;
    }

    arith::Analyzer analyzer;
    for (size_t i = 0; i < region->region.size(); ++i) {
      const Range &r = region->region[i];
      if (!IsBlockUniformExpr(r->min) || !IsBlockUniformExpr(r->extent)) {
        if (reason) {
          *reason = "queried region depends on thread index";
        }
        return false;
      }
      PrimExpr simplified_extent = analyzer.Simplify(r->extent);
      const auto *imm = simplified_extent.as<IntImmNode>();
      if (imm == nullptr || imm->value <= 0) {
        if (reason) {
          *reason = "queried region extent is not a positive static constant";
        }
        return false;
      }
      if (IsFragmentBuffer(buffer)) {
        if (!analyzer.CanProveEqual(r->min, 0) ||
            !analyzer.CanProveEqual(r->extent, buffer->shape[i])) {
          if (reason) {
            *reason = "fragment queries require a full fragment buffer";
          }
          return false;
        }
      }
    }
    return true;
  }

  static bool IsRegionProvablyInBounds(const BufferRegion &region,
                                       arith::Analyzer *analyzer) {
    const Buffer &buffer = region->buffer;
    if (buffer->shape.size() != region->region.size()) {
      return false;
    }
    for (size_t i = 0; i < region->region.size(); ++i) {
      const Range &r = region->region[i];
      if (!analyzer->CanProve(r->min >= 0) ||
          !analyzer->CanProve(r->min + r->extent <= buffer->shape[i])) {
        return false;
      }
    }
    return true;
  }

  void RegisterAllocatedBuffer(const Buffer &buffer) {
    if (!block_alloc_buffers_.empty()) {
      block_alloc_buffers_.back().push_back(buffer);
    } else {
      pending_prefix_.push_back(AllocBuffer(buffer));
    }
  }

  // Hoisted statements run before the statement that contains the query, so
  // they must not escape the expression context the query was evaluated in:
  // re-bind enclosing expression-level Let variables and keep the
  // short-circuit/conditional guards (if_then_else, &&, ||) that decided
  // whether the query is evaluated at all. Without the guard, a query such as
  // `T.if_then_else(i < n, T.any_of(S[i, 0:8]), False)` would read S[i, ...]
  // even when i is out of range.
  Stmt WrapInExprContext(Stmt stmt) const {
    if (!expr_guards_.empty()) {
      PrimExpr guard = expr_guards_.front();
      for (size_t i = 1; i < expr_guards_.size(); ++i) {
        guard = And(guard, expr_guards_[i]);
      }
      stmt = IfThenElse(guard, stmt);
    }
    // Innermost binding first: an inner Let value may refer to outer vars.
    for (auto it = expr_lets_.rbegin(); it != expr_lets_.rend(); ++it) {
      Map<Var, PrimExpr> vmap;
      vmap.Set(it->first, it->second);
      stmt = Substitute(stmt, vmap);
    }
    return stmt;
  }

  void EmitEvaluationStmt(Stmt stmt) {
    stmt = WrapInExprContext(std::move(stmt));
    if (in_while_condition_) {
      pending_condition_prefix_.push_back(std::move(stmt));
    } else {
      pending_prefix_.push_back(std::move(stmt));
    }
  }

  PrimExpr EmitCollectiveReduce(const BufferRegion &src_region,
                                LogicalQueryKind kind) {
    bool is_any = kind == LogicalQueryKind::kAny;
    std::string suffix = std::to_string(result_counter_++);
    std::string reduce_type = is_any ? "any" : "all";

    Buffer out_frag = decl_buffer({Integer(1)}, DataType::Bool(),
                                  "logical_" + reduce_type + "_out_" + suffix,
                                  "local.fragment");
    RegisterAllocatedBuffer(out_frag);
    uniform_buffers_.insert(out_frag);

    Buffer src_buf = src_region->buffer;
    PrimExpr reduce_src_region;
    if (IsSharedBuffer(src_buf)) {
      Array<PrimExpr> frag_shape;
      frag_shape.reserve(src_region->region.size());
      for (const Range &r : src_region->region) {
        frag_shape.push_back(r->extent);
      }
      Buffer in_frag = decl_buffer(
          frag_shape, src_buf->dtype,
          src_buf->name + "_logical_" + reduce_type + "_frag_" + suffix,
          "local.fragment");
      RegisterAllocatedBuffer(in_frag);

      PrimExpr copy_call = Call(
          DataType::Handle(), Op::Get("tl.tileop.copy"),
          {MakeRegionCall(src_region, kAccessRead),
           MakeRegionCall(MakeFullRegion(in_frag), kAccessWrite)});
      EmitEvaluationStmt(Evaluate(copy_call));
      reduce_src_region = MakeRegionCall(MakeFullRegion(in_frag), kAccessRead);
    } else {
      reduce_src_region = MakeRegionCall(src_region, kAccessRead);
    }

    PrimExpr reduce_call = Call(
        DataType::Handle(), Op::Get("tl.tileop.reduce"),
        {reduce_src_region,
         MakeRegionCall(MakeFullRegion(out_frag), kAccessWrite),
         StringImm(reduce_type), IntImm(DataType::Int(32), -1), Bool(true)});
    EmitEvaluationStmt(Evaluate(reduce_call));

    // Hand the result to the consumer through a per-thread scalar rather than
    // reading the fragment directly. In a T.Pipelined loop the consumer (e.g.
    // an `if` around a GEMM) may land in a later stage than the query; the
    // pipeline then multi-versions every buffer read across stages. Versioning
    // a local scalar is plain indexing, whereas a versioned fragment would turn
    // the reduce output into a sub-region, which ReduceOp rejects.
    Buffer result = decl_buffer({Integer(1)}, DataType::Bool(),
                                "logical_" + reduce_type + "_result_" + suffix,
                                "local");
    RegisterAllocatedBuffer(result);
    uniform_buffers_.insert(result);
    EmitEvaluationStmt(
        BufferStore(result, BufferLoad(out_frag, {Integer(0)}), {Integer(0)}));

    return BufferLoad(result, {Integer(0)});
  }

  // Elements scanned per early-exit check in the serial fallback. Each chunk
  // is unrolled and branch-free so the loads vectorize; the done-check runs
  // once per chunk.
  static constexpr int64_t kSerialScanChunk = 16;

  PrimExpr EmitLogicalSerialScan(const BufferRegion &src_region,
                                 LogicalQueryKind kind) {
    bool is_any = kind == LogicalQueryKind::kAny;
    std::string suffix = std::to_string(result_counter_++);
    std::string prefix = is_any ? "logical_any_serial_" : "logical_all_serial_";

    Buffer result =
        decl_buffer({Integer(1)}, DataType::Bool(), prefix + suffix, "local.var");
    RegisterAllocatedBuffer(result);

    EmitEvaluationStmt(BufferStore(result, Bool(!is_any), {Integer(0)}));

    int ndim = static_cast<int>(src_region->region.size());
    DataType idx_dtype = src_region->region[0]->extent->dtype;
    for (int d = 1; d < ndim; ++d) {
      if (src_region->region[d]->extent->dtype.bits() > idx_dtype.bits()) {
        idx_dtype = src_region->region[d]->extent->dtype;
      }
    }
    arith::Analyzer analyzer;
    PrimExpr total = make_const(idx_dtype, 1);
    for (int d = 0; d < ndim; ++d) {
      total = analyzer.Simplify(
          total * cast(idx_dtype, src_region->region[d]->extent));
    }

    // Load the element at row-major linear offset `linear` of the region.
    auto make_hit = [&](PrimExpr linear) {
      Array<PrimExpr> indices;
      indices.resize(ndim);
      for (int d = ndim - 1; d >= 0; --d) {
        const Range &r = src_region->region[d];
        PrimExpr extent = cast(idx_dtype, r->extent);
        PrimExpr local = d == 0 ? linear : floormod(linear, extent);
        indices.Set(d, r->min + cast(r->min->dtype, local));
        if (d > 0)
          linear = floordiv(linear, extent);
      }
      PrimExpr truth = MakeTruthValue(BufferLoad(src_region->buffer, indices));
      return is_any ? truth : Not(truth);
    };
    auto make_set = [&]() {
      return BufferStore(result, Bool(is_any), {Integer(0)});
    };

    const auto *total_imm = total.as<IntImmNode>();
    if (total_imm && total_imm->value <= kSerialScanChunk) {
      // Small region: one unrolled pass, no early-exit bookkeeping.
      Var i("logical_idx_" + suffix, idx_dtype);
      EmitEvaluationStmt(For(i, make_zero(idx_dtype), total, ForKind::kUnrolled,
                             IfThenElse(make_hit(i), make_set())));
      return BufferLoad(result, {Integer(0)});
    }

    // TIR has no `break`, so scan in fixed-size chunks and stop between
    // chunks once the decisive element has been seen. Without this, a
    // divergent query whose decisive element comes first reads the whole
    // region, where the tl::Any/tl::All loop it replaces returns at once.
    PrimExpr chunk_size = make_const(idx_dtype, kSerialScanChunk);
    PrimExpr num_chunks = analyzer.Simplify(floordiv(
        total + make_const(idx_dtype, kSerialScanChunk - 1), chunk_size));
    bool needs_tail_guard =
        !total_imm || total_imm->value % kSerialScanChunk != 0;

    Buffer chunk = decl_buffer({Integer(1)}, idx_dtype,
                               prefix + "chunk_" + suffix, "local.var");
    RegisterAllocatedBuffer(chunk);
    EmitEvaluationStmt(BufferStore(chunk, make_zero(idx_dtype), {Integer(0)}));
    PrimExpr chunk_idx = BufferLoad(chunk, {Integer(0)});

    Var j("logical_idx_" + suffix, idx_dtype);
    PrimExpr linear = chunk_idx * chunk_size + j;
    Stmt scan = IfThenElse(make_hit(linear), make_set());
    if (needs_tail_guard)
      scan = IfThenElse(linear < total, scan);
    Stmt body = SeqStmt({For(j, make_zero(idx_dtype), chunk_size,
                             ForKind::kUnrolled, scan),
                         BufferStore(chunk,
                                     chunk_idx + make_const(idx_dtype, 1),
                                     {Integer(0)})});
    PrimExpr not_done = BufferLoad(result, {Integer(0)});
    if (is_any)
      not_done = Not(not_done);
    EmitEvaluationStmt(While(And(chunk_idx < num_chunks, not_done), body));
    return BufferLoad(result, {Integer(0)});
  }

  Stmt VisitStmt(const Stmt &stmt) final {
    std::vector<Stmt> outer_prefix = std::move(pending_prefix_);
    pending_prefix_.clear();

    Stmt result = StmtExprMutator::VisitStmt(stmt);
    if (!pending_prefix_.empty()) {
      pending_prefix_.push_back(result);
      result = SeqStmt::Flatten(pending_prefix_);
    }

    pending_prefix_ = std::move(outer_prefix);
    return result;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    block_alloc_buffers_.push_back(op->alloc_buffers);
    Stmt visited = StmtExprMutator::VisitStmt_(op);
    Array<Buffer> updated_allocs = std::move(block_alloc_buffers_.back());
    block_alloc_buffers_.pop_back();

    if (updated_allocs.size() != op->alloc_buffers.size()) {
      SBlock block = Downcast<SBlock>(visited);
      block.CopyOnWrite()->alloc_buffers = std::move(updated_allocs);
      return block;
    }
    return visited;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tirx::attr::thread_extent) {
      return StmtExprMutator::VisitStmt_(op);
    }
    IterVar thread = Downcast<IterVar>(op->node);
    runtime::ThreadScope scope =
        runtime::ThreadScope::Create(thread->thread_tag);
    if (scope.rank != 1) {
      return StmtExprMutator::VisitStmt_(op);
    }
    env_threads_.push_back(thread);
    Stmt visited = StmtExprMutator::VisitStmt_(op);
    env_threads_.pop_back();
    return visited;
  }

  Stmt VisitStmt_(const BindNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    var_bindings_.insert_or_assign(op->var, value);
    if (!IsBlockUniformExpr(value)) {
      non_uniform_vars_.insert(op->var);
    }
    if (value.same_as(op->value)) {
      return GetRef<Stmt>(op);
    }
    return Bind(op->var, value, op->span);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr condition = VisitExpr(op->condition);
    bool prev_uniform = is_block_uniform_;
    is_block_uniform_ = prev_uniform && IsBlockUniformExpr(condition);

    Stmt then_case = VisitStmt(op->then_case);
    Optional<Stmt> else_case = op->else_case.defined()
                                   ? Optional<Stmt>(VisitStmt(op->else_case.value()))
                                   : Optional<Stmt>();
    is_block_uniform_ = prev_uniform;

    if (condition.same_as(op->condition) && then_case.same_as(op->then_case) &&
        else_case.same_as(op->else_case)) {
      return GetRef<Stmt>(op);
    }
    return IfThenElse(condition, then_case, else_case, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    PrimExpr min = VisitExpr(op->min);
    PrimExpr extent = VisitExpr(op->extent);
    Optional<PrimExpr> step = op->step.defined()
                                  ? Optional<PrimExpr>(VisitExpr(op->step.value()))
                                  : Optional<PrimExpr>();

    bool bounds_uniform = IsBlockUniformExpr(min) &&
                          IsBlockUniformExpr(extent) &&
                          (!step.defined() || IsBlockUniformExpr(step.value()));
    bool is_parallel = op->kind == ForKind::kParallel;

    bool prev_uniform = is_block_uniform_;
    is_block_uniform_ = prev_uniform && bounds_uniform && !is_parallel;

    bool added_non_uniform = false;
    if (is_parallel || !bounds_uniform) {
      added_non_uniform = non_uniform_vars_.insert(op->loop_var).second;
    }

    Stmt body = VisitStmt(op->body);

    if (added_non_uniform) {
      non_uniform_vars_.erase(op->loop_var);
    }
    is_block_uniform_ = prev_uniform;

    if (min.same_as(op->min) && extent.same_as(op->extent) &&
        step.same_as(op->step) && body.same_as(op->body)) {
      return GetRef<Stmt>(op);
    }
    auto n = CopyOnWrite(op);
    n->min = std::move(min);
    n->extent = std::move(extent);
    n->step = std::move(step);
    n->body = std::move(body);
    return Stmt(n);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    bool prev_in_while = in_while_condition_;
    std::vector<Stmt> prev_cond_prefix = std::move(pending_condition_prefix_);
    pending_condition_prefix_.clear();

    in_while_condition_ = true;
    PrimExpr condition = VisitExpr(op->condition);
    in_while_condition_ = prev_in_while;

    std::vector<Stmt> condition_prefix = std::move(pending_condition_prefix_);
    pending_condition_prefix_ = std::move(prev_cond_prefix);

    bool prev_uniform = is_block_uniform_;
    is_block_uniform_ = prev_uniform && IsBlockUniformExpr(condition);
    Stmt body = VisitStmt(op->body);
    is_block_uniform_ = prev_uniform;

    if (condition_prefix.empty()) {
      if (condition.same_as(op->condition) && body.same_as(op->body)) {
        return GetRef<Stmt>(op);
      }
      return While(condition, body, op->span);
    }

    condition_prefix.push_back(IfThenElse(
        Not(condition),
        Evaluate(Call(DataType::Void(), builtin::break_loop(), {}))));
    condition_prefix.push_back(body);
    return While(Bool(true), SeqStmt::Flatten(condition_prefix), op->span);
  }

  PrimExpr VisitExpr_(const LetNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    auto prev_binding = var_bindings_.find(op->var);
    std::optional<PrimExpr> saved_binding;
    if (prev_binding != var_bindings_.end()) {
      saved_binding = prev_binding->second;
    }
    bool had_non_uniform = non_uniform_vars_.count(op->var) > 0;

    var_bindings_.insert_or_assign(op->var, value);
    if (!IsBlockUniformExpr(value)) {
      non_uniform_vars_.insert(op->var);
    }
    expr_lets_.emplace_back(op->var, value);
    PrimExpr body = VisitExpr(op->body);
    expr_lets_.pop_back();

    if (saved_binding.has_value()) {
      var_bindings_.insert_or_assign(op->var, saved_binding.value());
    } else {
      var_bindings_.erase(op->var);
    }
    if (!had_non_uniform) {
      non_uniform_vars_.erase(op->var);
    }

    if (value.same_as(op->value) && body.same_as(op->body)) {
      return GetRef<PrimExpr>(op);
    }
    return Let(op->var, value, body, op->span);
  }

  PrimExpr VisitGuarded(const PrimExpr &expr, PrimExpr guard) {
    expr_guards_.push_back(std::move(guard));
    PrimExpr result = VisitExpr(expr);
    expr_guards_.pop_back();
    return result;
  }

  // `a && b` and `a || b` short-circuit in device code: b only runs when a
  // is true (resp. false). Treat b like an if_then_else branch, both for
  // guarding hoisted statements and for convergence of collective lowering.
  std::pair<PrimExpr, PrimExpr> VisitShortCircuit(const PrimExpr &lhs,
                                                  const PrimExpr &rhs,
                                                  bool is_and) {
    PrimExpr a = VisitExpr(lhs);
    bool prev_uniform = expr_uniform_;
    expr_uniform_ = prev_uniform && IsBlockUniformExpr(a);
    PrimExpr b = VisitGuarded(rhs, is_and ? a : Not(a));
    expr_uniform_ = prev_uniform;
    return {a, b};
  }

  PrimExpr VisitExpr_(const AndNode *op) final {
    auto [a, b] = VisitShortCircuit(op->a, op->b, /*is_and=*/true);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return GetRef<PrimExpr>(op);
    }
    return And(a, b, op->span);
  }

  PrimExpr VisitExpr_(const OrNode *op) final {
    auto [a, b] = VisitShortCircuit(op->a, op->b, /*is_and=*/false);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return GetRef<PrimExpr>(op);
    }
    return Or(a, b, op->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::if_then_else()) && op->args.size() == 3U) {
      PrimExpr cond = VisitExpr(op->args[0]);
      bool prev_uniform = expr_uniform_;
      expr_uniform_ = prev_uniform && IsBlockUniformExpr(cond);
      PrimExpr true_val = VisitGuarded(op->args[1], cond);
      PrimExpr false_val = VisitGuarded(op->args[2], Not(cond));
      expr_uniform_ = prev_uniform;
      if (cond.same_as(op->args[0]) && true_val.same_as(op->args[1]) &&
          false_val.same_as(op->args[2])) {
        return GetRef<PrimExpr>(op);
      }
      return Call(op->dtype, op->op, {cond, true_val, false_val}, op->span);
    }

    std::optional<LogicalQueryKind> kind = MatchLogicalQueryOp(op->op);
    if (!kind.has_value() || op->args.size() != 1U) {
      return StmtExprMutator::VisitExpr_(op);
    }

    PrimExpr region_arg = VisitExpr(op->args[0]);
    BufferRegion src_region = NormalizeToBufferRegion(region_arg);
    Buffer src_buf = src_region->buffer;
    ICHECK(IsSharedBuffer(src_buf) || IsFragmentBuffer(src_buf))
        << "LowerLogicalQuery expects a shared or fragment region, got scope "
        << src_buf.scope();

    arith::Analyzer analyzer;
    for (const Range &r : src_region->region) {
      if (analyzer.CanProve(r->extent == 0)) {
        return Bool(kind.value() == LogicalQueryKind::kAll);
      }
    }

    // A query that provably stays inside its buffer has no side effects and
    // cannot fault, so evaluating it speculatively (ahead of, and regardless
    // of, its enclosing if_then_else/&&/|| conditions) is safe. Doing so keeps
    // collective lowering available for e.g. `tx == 0 && T.any_of(frag)`.
    // Otherwise the hoisted statements keep the enclosing guards.
    std::vector<PrimExpr> saved_guards;
    bool saved_expr_uniform = expr_uniform_;
    bool speculate = !expr_guards_.empty() &&
                     IsRegionProvablyInBounds(src_region, &analyzer);
    if (speculate) {
      saved_guards.swap(expr_guards_);
      expr_uniform_ = true;
    }
    auto restore = [&]() {
      if (speculate) {
        expr_guards_.swap(saved_guards);
        expr_uniform_ = saved_expr_uniform;
      }
    };

    std::string reason;
    if (CanUseCollectiveReduce(src_region, &reason)) {
      PrimExpr result = EmitCollectiveReduce(src_region, kind.value());
      restore();
      return result;
    }

    if (IsSharedBuffer(src_buf)) {
      PrimExpr result = EmitLogicalSerialScan(src_region, kind.value());
      restore();
      return result;
    }
    restore();

    const char *op_name =
        kind.value() == LogicalQueryKind::kAny ? "T.any_of" : "T.all_of";
    LOG(FATAL) << op_name << " on distributed fragment buffer `"
               << src_buf->name << "` requires collective reduction, which is "
               << "unavailable here (" << reason << ").";
    return PrimExpr();
  }

  int64_t warp_size_{32};
  // Statement-level convergence (IfThenElse/For/While ancestors).
  bool is_block_uniform_{true};
  // Expression-level convergence (if_then_else/&&/|| ancestors).
  bool expr_uniform_{true};
  bool in_while_condition_{false};
  int result_counter_{0};
  std::vector<IterVar> env_threads_;
  std::vector<Array<Buffer>> block_alloc_buffers_;
  std::vector<Stmt> pending_prefix_;
  std::vector<Stmt> pending_condition_prefix_;
  // Conditions under which the expression being visited is evaluated.
  std::vector<PrimExpr> expr_guards_;
  // Enclosing expression-level Let bindings, outermost first.
  std::vector<std::pair<Var, PrimExpr>> expr_lets_;
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      var_bindings_;
  VarSet non_uniform_vars_;
  BufferSet uniform_buffers_;
};

int64_t ResolveTargetWarpSize(const PrimFunc &func) {
  auto target_opt = func->GetAttr<Target>(tvm::attr::kTarget);
  if (!target_opt.defined()) {
    return 32;
  }
  Target target = target_opt.value();
  if (target->kind->name == "rocm") {
    if (auto mcpu_opt = target->GetAttr<String>("mcpu")) {
      std::string mcpu = mcpu_opt.value();
      if (mcpu.rfind("gfx10", 0) == 0 || mcpu.rfind("gfx11", 0) == 0 ||
          mcpu.rfind("gfx12", 0) == 0) {
        return 32;
      }
      if (mcpu.rfind("gfx9", 0) == 0) {
        return 64;
      }
    }
  }
  if (auto warp_size_attr = target->GetAttr<Integer>("thread_warp_size")) {
    return warp_size_attr.value()->value;
  }
  if (target->kind->name == "cuda") {
    return 32;
  }
  return 0;
}

} // namespace

namespace transform {

tvm::transform::Pass LowerLogicalQuery() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    int64_t warp_size = ResolveTargetWarpSize(f);
    return LogicalQueryLowerer::Lower(std::move(f), warp_size);
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.LowerLogicalQuery", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerLogicalQuery", LowerLogicalQuery);
}

} // namespace transform

} // namespace tl
} // namespace tvm
