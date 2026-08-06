#include "operators/matmul.h"
#include "utils/operator_utils.h"

namespace infini
{

    MatmulObj::MatmulObj(GraphObj *graph, Tensor A, Tensor B, Tensor C, bool transA,
                         bool transB)
        : OperatorObj(OpType::MatMul, TensorVec{A, B}, {C}),
          transA(transA), transB(transB)
    {
        IT_ASSERT(checkValid(graph));
    }

    string MatmulObj::toString() const
    {
        std::ostringstream os;
        os << "Matmul([" << (transA ? "A^T" : "A") << "," << (transB ? "B^T" : "B]")
           << ",A=" << inputs[0]->getGuid()
           << ",B=" << inputs[1]->getGuid() << ",C=" << outputs[0]->getGuid()
           << ",mnk=[" << m << "," << n << "," << k << "])";
        return os.str();
    }

    optional<vector<Shape>> MatmulObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 matmul 操作后的 shape
        // REF: https://github.com/onnx/onnx/blob/main/docs/Operators.md#gemm
        // =================================== 作业 ===================================
        // only last dim is for matmul, the others are batch
        Shape shapeA = inputs[0]->getDims();
        Shape shapeB = inputs[1]->getDims();

        size_t rankA = shapeA.size();
        size_t rankB = shapeB.size();

        int rowA = shapeA[rankA - 2];
        int colA = shapeA[rankA - 1];
        int rowB = shapeB[rankB - 2];
        int colB = shapeB[rankB - 1];

        // m * k, k * n
        int m = transA ? colA : rowA;
        int kA = transA ? rowA : colA;
        int kB = transB ? colB : rowB;
        int n = transB ? rowB : colB;

        IT_ASSERT(kA == kB, "matmul tensor shape not match.");
        auto batchA = Shape(shapeA.begin(), shapeA.end() - 2);
        auto batchB = Shape(shapeB.begin(), shapeB.end() - 2);

        auto ans = infer_broadcast(batchA, batchB);
        ans.push_back(m);
        ans.push_back(n);

        return std::optional(std::vector<Shape>{ans});
    }

} // namespace infini