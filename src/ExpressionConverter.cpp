// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Joris Gillis, YACODA

#include "ExpressionConverter.h"
#include "EquationGenerator.h"
#include "ParseTreeNavigator.h"
#include "Utils.hpp"

#define ONNX_ML 1
#define ONNX_NAMESPACE onnx
#include <onnx/onnx_pb.h>

#include <cmath>
#include <stdexcept>
#include <cctype>

namespace lacemodelica {

const std::map<std::string, std::string> kRelationalOpMap = {
    {">", "Greater"},
    {"<", "Less"},
    {">=", "GreaterOrEqual"},
    {"<=", "LessOrEqual"},
    {"==", "Equal"}
    // Note: "<>" (not equal) is handled specially as Equal + Not
};

const std::map<std::string, std::string> kMathFunctionMap = {
    // Trigonometric
    {"sin", "Sin"}, {"cos", "Cos"}, {"tan", "Tan"},
    {"asin", "Asin"}, {"acos", "Acos"}, {"atan", "Atan"},
    // Hyperbolic
    {"sinh", "Sinh"}, {"cosh", "Cosh"}, {"tanh", "Tanh"},
    // Exponential and logarithmic
    {"exp", "Exp"}, {"log", "Log"}, {"sqrt", "Sqrt"},
    // Rounding and sign
    {"abs", "Abs"}, {"ceil", "Ceil"}, {"floor", "Floor"}, {"sign", "Sign"}
};

// Structure to hold both positional and named arguments
struct FunctionCallArguments {
    std::vector<basemodelica::BaseModelicaParser::ExpressionContext*> positional;
    std::map<std::string, basemodelica::BaseModelicaParser::ExpressionContext*> named;
};

// Collect all function arguments (positional and named)
FunctionCallArguments collectAllFunctionArguments(
    basemodelica::BaseModelicaParser::FunctionArgumentsContext* funcArgs) {
    FunctionCallArguments result;

    if (!funcArgs) return result;

    // Case 1: Only named arguments (no positional first expression)
    if (funcArgs->namedArguments()) {
        auto namedArgs = funcArgs->namedArguments();
        for (auto* namedArg : namedArgs->namedArgument()) {
            std::string paramName = stripQuotes(namedArg->IDENT()->getText());
            if (auto* funcArg = namedArg->functionArgument()) {
                if (auto* expr = funcArg->expression()) {
                    result.named[paramName] = expr;
                }
            }
        }
        return result;
    }

    // Case 2: Starts with positional expression
    if (auto firstExpr = funcArgs->expression()) {
        result.positional.push_back(firstExpr);
    }

    // Process remaining arguments (can be positional or switch to named)
    auto nonFirst = funcArgs->functionArgumentsNonFirst();
    while (nonFirst) {
        // Check if we've switched to named arguments
        if (nonFirst->namedArguments()) {
            auto namedArgs = nonFirst->namedArguments();
            for (auto* namedArg : namedArgs->namedArgument()) {
                std::string paramName = stripQuotes(namedArg->IDENT()->getText());
                if (auto* funcArg = namedArg->functionArgument()) {
                    if (auto* expr = funcArg->expression()) {
                        result.named[paramName] = expr;
                    }
                }
            }
            break;  // Named arguments must be last
        }

        // Still positional argument
        if (auto funcArg = nonFirst->functionArgument()) {
            if (auto expr = funcArg->expression()) {
                result.positional.push_back(expr);
            }
        }
        nonFirst = nonFirst->functionArgumentsNonFirst();
    }

    return result;
}

// Resolve arguments to correct order based on function signature
std::vector<basemodelica::BaseModelicaParser::ExpressionContext*>
resolveArgumentOrder(const FunctionCallArguments& args, const Function* func) {
    std::vector<basemodelica::BaseModelicaParser::ExpressionContext*> result;
    result.resize(func->inputs.size(), nullptr);

    // First, place positional arguments
    for (size_t i = 0; i < args.positional.size() && i < func->inputs.size(); i++) {
        result[i] = args.positional[i];
    }

    // Then, place named arguments by finding their position in the function signature
    for (const auto& [name, expr] : args.named) {
        bool found = false;
        for (size_t i = 0; i < func->inputs.size(); i++) {
            if (func->inputs[i].name == name) {
                if (result[i] != nullptr) {
                    throw std::runtime_error("Parameter '" + name + "' specified both positionally and by name");
                }
                result[i] = expr;
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Unknown parameter name: " + name);
        }
    }

    // Check all arguments are provided
    for (size_t i = 0; i < result.size(); i++) {
        if (result[i] == nullptr) {
            throw std::runtime_error("Missing argument for parameter: " + func->inputs[i].name);
        }
    }

    return result;
}

std::vector<basemodelica::BaseModelicaParser::ExpressionContext*>
collectFunctionArguments(basemodelica::BaseModelicaParser::FunctionArgumentsContext* funcArgs) {
    std::vector<basemodelica::BaseModelicaParser::ExpressionContext*> arguments;

    if (!funcArgs) return arguments;

    if (auto firstExpr = funcArgs->expression()) {
        arguments.push_back(firstExpr);
    }

    auto nonFirst = funcArgs->functionArgumentsNonFirst();
    while (nonFirst) {
        if (auto funcArg = nonFirst->functionArgument()) {
            if (auto expr = funcArg->expression()) {
                arguments.push_back(expr);
            }
        }
        nonFirst = nonFirst->functionArgumentsNonFirst();
    }

    return arguments;
}

// The number of dimensions of a tensor, where it is known: that of a declared variable, or of the
// transpose of such a tensor. -1 if unknown.
int tensorRank(const std::string& tensorName, const ConversionContext& ctx) {
    auto it = ctx.info.variableIndex.find(tensorName);
    if (it != ctx.info.variableIndex.end()) {
        return static_cast<int>(ctx.info.variables[it->second].dimensions.size());
    }
    for (const auto& node : ctx.graph->node()) {
        if (node.op_type() == "Transpose" && node.output_size() == 1 && node.output(0) == tensorName) {
            return tensorRank(node.input(0), ctx);
        }
    }
    return -1;
}

// -----------------------------------------------------------------------------
// Main Entry Point
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convert(antlr4::ParserRuleContext* expr, const ConversionContext& ctx) {
    if (!expr) {
        throw std::runtime_error("Null expression context");
    }

    if (auto* exprCtx = dynamic_cast<basemodelica::BaseModelicaParser::ExpressionContext*>(expr)) {
        if (auto* exprNoDecoration = exprCtx->expressionNoDecoration()) {
            if (auto* ifExpr = exprNoDecoration->ifExpression()) {
                return convertIfExpression(ifExpr, ctx);
            }
            if (auto* simpleExpr = exprNoDecoration->simpleExpression()) {
                return convertSimpleExpression(simpleExpr, ctx);
            }
        }
    } else if (auto* exprNoDecoration = dynamic_cast<basemodelica::BaseModelicaParser::ExpressionNoDecorationContext*>(expr)) {
        if (auto* ifExpr = exprNoDecoration->ifExpression()) {
            return convertIfExpression(ifExpr, ctx);
        }
        if (auto* simpleExpr = exprNoDecoration->simpleExpression()) {
            return convertSimpleExpression(simpleExpr, ctx);
        }
    } else if (auto* simpleExpr = dynamic_cast<basemodelica::BaseModelicaParser::SimpleExpressionContext*>(expr)) {
        return convertSimpleExpression(simpleExpr, ctx);
    }

    throw std::runtime_error("Unsupported expression type: " + expr->getText());
}

// -----------------------------------------------------------------------------
// If Expression
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertIfExpression(
    basemodelica::BaseModelicaParser::IfExpressionContext* expr,
    const ConversionContext& ctx) {

    auto expressions = expr->expressionNoDecoration();

    if (expressions.size() < 3) {
        throw std::runtime_error("Invalid if expression structure");
    }
    if (expressions.size() % 2 != 1) {
        throw std::runtime_error("Invalid if expression structure: expected odd number of expressions");
    }

    auto builder = ctx.builder();
    std::string condTensor = convert(expressions[0], ctx);

    onnx::GraphProto thenBranch;
    thenBranch.set_name("then_branch");
    auto thenBuilder = builder.forSubgraph(&thenBranch);
    std::string thenResult = convert(expressions[1], ctx.withGraph(&thenBranch));
    thenBuilder.addScalarDoubleOutput(thenResult);

    onnx::GraphProto elseBranch;
    elseBranch.set_name("else_branch");
    auto elseBuilder = builder.forSubgraph(&elseBranch);
    auto elseCtx = ctx.withGraph(&elseBranch);
    std::string elseResult = (expressions.size() == 3)
        ? convert(expressions[2], elseCtx)
        : convertNestedIfElse(expressions, 2, elseCtx);
    elseBuilder.addScalarDoubleOutput(elseResult);

    return builder.addIfNode(condTensor, thenBranch, elseBranch);
}

std::string ExpressionConverter::convertNestedIfElse(
    const std::vector<basemodelica::BaseModelicaParser::ExpressionNoDecorationContext*>& expressions,
    size_t startIdx,
    const ConversionContext& ctx) {

    size_t remaining = expressions.size() - startIdx;

    if (remaining == 1) {
        return convert(expressions[startIdx], ctx);
    }

    auto builder = ctx.builder();
    std::string condTensor = convert(expressions[startIdx], ctx);

    onnx::GraphProto thenBranch;
    thenBranch.set_name("then_branch");
    std::string thenResult = convert(expressions[startIdx + 1], ctx.withGraph(&thenBranch));
    builder.forSubgraph(&thenBranch).addScalarDoubleOutput(thenResult);

    onnx::GraphProto elseBranch;
    elseBranch.set_name("else_branch");
    std::string elseResult = convertNestedIfElse(expressions, startIdx + 2, ctx.withGraph(&elseBranch));
    builder.forSubgraph(&elseBranch).addScalarDoubleOutput(elseResult);

    return builder.addIfNode(condTensor, thenBranch, elseBranch, "If_nested");
}

// -----------------------------------------------------------------------------
// Simple Expression (Logical)
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertSimpleExpression(
    basemodelica::BaseModelicaParser::SimpleExpressionContext* expr,
    const ConversionContext& ctx) {

    auto logicalExprs = expr->logicalExpression();
    if (logicalExprs.empty()) {
        throw std::runtime_error("Empty simple expression");
    }

    auto* logicalExpr = logicalExprs[0];
    auto logicalTerms = logicalExpr->logicalTerm();
    if (logicalTerms.empty()) {
        throw std::runtime_error("Empty logical expression");
    }

    auto* logicalTerm = logicalTerms[0];
    auto logicalFactors = logicalTerm->logicalFactor();
    if (logicalFactors.empty()) {
        throw std::runtime_error("Empty logical term");
    }

    auto builder = ctx.builder();
    std::string resultTensor;

    for (size_t i = 0; i < logicalFactors.size(); i++) {
        auto* logicalFactor = logicalFactors[i];
        auto* relation = logicalFactor->relation();
        if (!relation) {
            throw std::runtime_error("No relation in logical factor");
        }

        std::string factorTensor = convertRelation(relation, ctx);

        if (logicalFactor->children.size() > 1) {
            factorTensor = builder.addUnaryOp("Not", factorTensor);
        }

        resultTensor = (i == 0) ? factorTensor
            : builder.addBinaryOp("And", resultTensor, factorTensor);
    }

    return resultTensor;
}

// -----------------------------------------------------------------------------
// Relational Expression
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertRelation(
    basemodelica::BaseModelicaParser::RelationContext* relation,
    const ConversionContext& ctx) {

    auto arithmeticExprs = relation->arithmeticExpression();
    if (arithmeticExprs.empty()) {
        throw std::runtime_error("No arithmetic expression in relation");
    }

    if (arithmeticExprs.size() > 1) {
        auto relOp = relation->relationalOperator();
        if (!relOp) {
            throw std::runtime_error("Multiple arithmetic expressions but no relational operator");
        }

        auto builder = ctx.builder();
        std::string leftTensor = convertArithmeticExpression(arithmeticExprs[0], ctx);
        std::string rightTensor = convertArithmeticExpression(arithmeticExprs[1], ctx);
        std::string opText = relOp->getText();

        auto it = kRelationalOpMap.find(opText);
        if (it != kRelationalOpMap.end()) {
            return builder.addBinaryOp(it->second, leftTensor, rightTensor);
        } else if (opText == "<>") {
            std::string equalResult = builder.addBinaryOp("Equal", leftTensor, rightTensor);
            return builder.addUnaryOp("Not", equalResult);
        } else {
            throw std::runtime_error("Unsupported relational operator: " + opText);
        }
    }

    return convertArithmeticExpression(arithmeticExprs[0], ctx);
}

// -----------------------------------------------------------------------------
// Arithmetic Expression
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertArithmeticExpression(
    basemodelica::BaseModelicaParser::ArithmeticExpressionContext* expr,
    const ConversionContext& ctx) {

    auto terms = expr->term();
    auto addOps = expr->addOperator();

    if (terms.empty()) {
        throw std::runtime_error("Empty arithmetic expression");
    }

    auto builder = ctx.builder();
    size_t termIndex = 0;
    size_t opIndex = 0;

    std::string result = convertTerm(terms[termIndex++], ctx);

    // Handle leading unary operator
    if (addOps.size() > terms.size() - 1) {
        std::string opText = addOps[opIndex++]->getText();
        if (opText == "-") {
            result = builder.addUnaryOp("Neg", result);
        } else if (opText != "+") {
            throw std::runtime_error("Unsupported leading operator: " + opText);
        }
    }

    while (opIndex < addOps.size()) {
        std::string opText = addOps[opIndex++]->getText();
        std::string rightTensor = convertTerm(terms[termIndex++], ctx);

        std::string onnxOp;
        if (opText == "+" || opText == ".+") {
            onnxOp = "Add";
        } else if (opText == "-" || opText == ".-") {
            onnxOp = "Sub";
        } else {
            throw std::runtime_error("Unsupported add operator: " + opText);
        }

        result = builder.addBinaryOp(onnxOp, result, rightTensor);
    }

    return result;
}

// -----------------------------------------------------------------------------
// Term (Multiplication/Division)
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertTerm(
    basemodelica::BaseModelicaParser::TermContext* expr,
    const ConversionContext& ctx) {

    auto factors = expr->factor();
    auto mulOps = expr->mulOperator();

    if (factors.empty()) {
        throw std::runtime_error("Empty term");
    }

    auto builder = ctx.builder();
    std::string result = convertFactor(factors[0], ctx);

    for (size_t i = 0; i < mulOps.size(); i++) {
        std::string opText = mulOps[i]->getText();
        std::string rightTensor = convertFactor(factors[i + 1], ctx);

        std::string onnxOp;
        if (opText == "*") {
            // A product with a matrix is a matrix product: matrix * matrix, matrix * vector and
            // vector * matrix (MLS 10.6.4). Otherwise elementwise, as for a scalar factor.
            int leftRank = tensorRank(result, ctx);
            int rightRank = tensorRank(rightTensor, ctx);
            bool matrixProduct = (leftRank == 2 && (rightRank == 1 || rightRank == 2)) ||
                                 (leftRank == 1 && rightRank == 2);
            onnxOp = matrixProduct ? "MatMul" : "Mul";
        } else if (opText == "/" || opText == "./") {
            onnxOp = "Div";
        } else if (opText == ".*") {
            onnxOp = "Mul";
        } else {
            throw std::runtime_error("Unsupported mul operator: " + opText);
        }

        result = builder.addBinaryOp(onnxOp, result, rightTensor);
    }

    return result;
}

// -----------------------------------------------------------------------------
// Factor (Exponentiation)
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertFactor(
    basemodelica::BaseModelicaParser::FactorContext* expr,
    const ConversionContext& ctx) {

    auto primaries = expr->primary();

    if (primaries.empty()) {
        throw std::runtime_error("Empty factor");
    }

    std::string result = convertPrimary(primaries[0], ctx);

    if (primaries.size() > 1) {
        std::string exponentTensor = convertPrimary(primaries[1], ctx);
        result = ctx.builder().addBinaryOp("Pow", result, exponentTensor);
    }

    return result;
}

// -----------------------------------------------------------------------------
// Integer Value of an Expression
// -----------------------------------------------------------------------------

std::string ExpressionConverter::castToInt64(
    const std::string& tensor,
    const ConversionContext& ctx) {

    // An index or bound may come out as a double: a parameter is a double input
    std::string int64Tensor = ctx.builder().makeTensorName("idx_int64");
    auto* castNode = ctx.graph->add_node();
    castNode->set_op_type("Cast");
    castNode->set_name(int64Tensor + "_Cast");
    castNode->add_input(tensor);
    castNode->add_output(int64Tensor);
    auto* toAttr = castNode->add_attribute();
    toAttr->set_name("to");
    toAttr->set_type(onnx::AttributeProto::INT);
    toAttr->set_i(7);  // ONNX TensorProto::INT64
    return int64Tensor;
}

// -----------------------------------------------------------------------------
// Primary (Literals, Variables, Function Calls)
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertPrimary(
    basemodelica::BaseModelicaParser::PrimaryContext* expr,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();

    // 1. Number literal (UNSIGNED_NUMBER for floats, UNSIGNED_INTEGER for ints)
    if (expr->UNSIGNED_NUMBER() || expr->UNSIGNED_INTEGER()) {
        std::string value = expr->UNSIGNED_NUMBER()
            ? expr->UNSIGNED_NUMBER()->getText()
            : expr->UNSIGNED_INTEGER()->getText();
        auto* constant = ctx.graph->add_initializer();
        std::string constName = "const_" + std::to_string(ctx.nodeCounter++);
        constant->set_name(constName);
        constant->set_data_type(onnx::TensorProto::DOUBLE);
        constant->add_double_data(std::stod(value));
        return constName;
    }

    // 2. Boolean literals
    std::string text = expr->getText();
    if (text == "true" || text == "false") {
        auto* constant = ctx.graph->add_initializer();
        std::string constName = "const_" + std::to_string(ctx.nodeCounter++);
        constant->set_name(constName);
        constant->set_data_type(onnx::TensorProto::BOOL);
        constant->add_int32_data(text == "true" ? 1 : 0);
        return constName;
    }

    // 3. Function call
    if (expr->functionCallArgs()) {
        std::string funcName;
        if (expr->componentReference()) {
            funcName = stripQuotes(expr->componentReference()->getText());
        } else {
            size_t parenPos = text.find("(");
            if (parenPos == std::string::npos) {
                throw std::runtime_error("Malformed function call: " + text);
            }
            funcName = text.substr(0, parenPos);
        }

        if (ParseTreeNavigator::isDerCall(expr)) {
            return convertDerCall(expr, ctx);
        }

        // Check for reduction functions with for-loop syntax: sum(expr for i in 1:n)
        if (funcName == "sum" || funcName == "product") {
            auto funcArgs = expr->functionCallArgs()->functionArguments();
            if (funcArgs && funcArgs->forIndex()) {
                return convertReductionExpression(funcName, funcArgs->expression(),
                                                   funcArgs->forIndex(), ctx);
            }
            // Fall through to handle sum/product on arrays without for-loop
        }

        // min(a, b) and max(a, b); the reductions over an array are not supported
        if (funcName == "min" || funcName == "max") {
            auto allArgs = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments());
            if (allArgs.positional.size() != 2 || !allArgs.named.empty()) {
                throw std::runtime_error("Only " + funcName + "(a, b) is supported: " + text);
            }
            std::string a = convert(allArgs.positional[0], ctx);
            std::string b = convert(allArgs.positional[1], ctx);
            return builder.addBinaryOp(funcName == "min" ? "Min" : "Max", a, b);
        }

        // cat(k, A, B, ...) puts the arrays A, B, ... one after the other along dimension k
        // (MLS 10.4.2)
        if (funcName == "cat") {
            auto allArgs = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments());
            if (allArgs.positional.size() < 2 || !allArgs.named.empty()) {
                throw std::runtime_error("cat() takes a dimension and one or more arrays: " + text);
            }
            std::string dimension = allArgs.positional[0]->getText();
            if (dimension.empty() || dimension.find_first_not_of("0123456789") != std::string::npos ||
                std::stoll(dimension) < 1) {
                throw std::runtime_error("Only a positive integer literal is supported as the dimension of cat(): " + text);
            }
            std::vector<std::string> arrays;
            for (size_t i = 1; i < allArgs.positional.size(); i++) {
                arrays.push_back(convert(allArgs.positional[i], ctx));
            }
            return builder.addConcat(arrays, std::stoll(dimension) - 1);
        }

        // fill(s, n1, n2, ...) is the n1 x n2 x ... array with every element s (MLS 10.3.3)
        if (funcName == "fill") {
            auto allArgs = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments());
            if (allArgs.positional.size() < 2 || !allArgs.named.empty()) {
                throw std::runtime_error("fill() takes a value and one or more sizes: " + text);
            }
            std::vector<basemodelica::BaseModelicaParser::ExpressionContext*> sizes(
                allArgs.positional.begin() + 1, allArgs.positional.end());
            return convertFill(allArgs.positional[0], 0.0, sizes, ctx);
        }

        // linspace(x1, x2, n) is the vector of n values at equal distances from x1 to x2:
        // x1 + (x2 - x1)*(i - 1)/(n - 1) for i = 1, ..., n (MLS 10.3.3)
        if (funcName == "linspace") {
            auto allArgs = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments());
            if (allArgs.positional.size() != 3 || !allArgs.named.empty()) {
                throw std::runtime_error("linspace() takes two values and a number of values: " + text);
            }
            std::string first = convert(allArgs.positional[0], ctx);
            std::string last = convert(allArgs.positional[1], ctx);
            std::string number = allArgs.positional[2]->getText();
            // The numbers 0, ..., n - 1 and the number of intervals n - 1
            std::string indices;
            std::string intervals;
            if (!number.empty() && number.find_first_not_of("0123456789") == std::string::npos) {
                int64_t n = std::stoll(number);
                if (n < 2) {
                    throw std::runtime_error("linspace() needs at least two values: " + text);
                }
                std::vector<double> values(n);
                for (int64_t i = 0; i < n; i++) values[i] = static_cast<double>(i);
                indices = builder.addDoubleArrayConstant(values);
                intervals = builder.addDoubleConstant(static_cast<double>(n - 1));
            } else {
                // A number that is computed in the graph, for example from a parameter
                std::string n = convert(allArgs.positional[2], ctx);
                std::string start = builder.addInt64Constant(0);
                std::string limit = castToInt64(n, ctx);
                std::string delta = builder.addInt64Constant(1);
                std::string range = builder.makeTensorName("range");
                auto* rangeNode = ctx.graph->add_node();
                rangeNode->set_op_type("Range");
                rangeNode->set_name(range + "_Range");
                rangeNode->add_input(start);
                rangeNode->add_input(limit);
                rangeNode->add_input(delta);
                rangeNode->add_output(range);
                indices = builder.makeTensorName("range_dbl");
                auto* castNode = ctx.graph->add_node();
                castNode->set_op_type("Cast");
                castNode->set_name(indices + "_Cast");
                castNode->add_input(range);
                castNode->add_output(indices);
                auto* toAttr = castNode->add_attribute();
                toAttr->set_name("to");
                toAttr->set_type(onnx::AttributeProto::INT);
                toAttr->set_i(11);  // ONNX TensorProto::DOUBLE
                intervals = builder.addBinaryOp("Sub", n, builder.addDoubleConstant(1.0));
            }
            std::string step = builder.addBinaryOp("Div", builder.addBinaryOp("Sub", last, first), intervals);
            return builder.addBinaryOp("Add", first, builder.addBinaryOp("Mul", indices, step));
        }

        // transpose(A) permutes the first two dimensions of A, which must have at least two
        // (MLS 10.3.5). The rank comes from the declaration of the variable A refers to (tensorRank).
        if (funcName == "transpose") {
            auto allArgs = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments());
            if (allArgs.positional.size() != 1 || !allArgs.named.empty()) {
                throw std::runtime_error("transpose() takes one array: " + text);
            }
            std::string array = convert(allArgs.positional[0], ctx);
            int rank = tensorRank(array, ctx);
            if (rank < 0) {
                throw std::runtime_error("transpose() is only supported of a variable, whose declaration "
                                         "gives its number of dimensions, or of its transpose: " + text);
            }
            if (rank < 2) {
                throw std::runtime_error("transpose() needs an array of at least two dimensions: " + text);
            }
            std::vector<int64_t> perm(rank);
            for (int i = 0; i < rank; i++) perm[i] = i;
            std::swap(perm[0], perm[1]);
            return builder.addTranspose(array, perm);
        }

        // delay() is an input of the graph, see ModelInfo::delays
        if (funcName == "delay") {
            for (const auto& delay : ctx.info.delays) {
                if (delay.callContext == expr) {
                    return delay.variableName;
                }
            }
            throw std::runtime_error("delay() is only supported in equations outside for-loops: " + text);
        }

        std::string builtin = convertBuiltinFunction(expr, funcName, ctx);
        if (!builtin.empty()) {
            return builtin;
        }

        auto mathIt = kMathFunctionMap.find(funcName);
        if (mathIt != kMathFunctionMap.end()) {
            auto funcArgs = expr->functionCallArgs()->functionArguments();
            if (!funcArgs || !funcArgs->expression()) {
                throw std::runtime_error("Function " + funcName + " requires arguments");
            }
            std::string argTensor = convert(funcArgs->expression(), ctx);
            return builder.addUnaryOp(mathIt->second, argTensor);
        }

        const Function* func = ctx.info.findFunction(funcName);
        if (func && !func->algorithmStatements.empty()) {
            return convertUserFunctionCall(funcName, expr, func, ctx);
        }

        throw std::runtime_error("Unsupported function call: " + funcName);
    }

    // 4. Component reference (variable or enum literal)
    if (expr->componentReference()) {
        auto compRef = expr->componentReference();
        std::string varName = stripQuotes(compRef->IDENT(0)->getText());

        // Check if this is an enum literal (e.g., 'State'.'off')
        // Enum literals have multiple IDENTs: TypeName.literalName
        if (compRef->IDENT().size() >= 2) {
            std::string typeName = varName;
            std::string literalName = stripQuotes(compRef->IDENT(1)->getText());

            // Look up enum type
            const EnumType* enumType = ctx.info.findEnumType(typeName);
            if (enumType) {
                int enumValue = enumType->getValue(literalName);
                if (enumValue >= 0) {
                    // Return the enum value as a double constant
                    return builder.addDoubleConstant(static_cast<double>(enumValue));
                }
                throw std::runtime_error("Unknown enum literal: " + typeName + "." + literalName);
            }
        }

        std::string baseTensor;
        bool isLoopIndex = false;
        if (ctx.variableMap && ctx.variableMap->find(varName) != ctx.variableMap->end()) {
            baseTensor = ctx.variableMap->at(varName);
            // Detect loop index variables (single letter like i, j, k in loop context)
            // These are int64 and need to be cast to double for arithmetic compatibility
            if (!ctx.tensorPrefix.empty() && varName.size() == 1 && std::isalpha(varName[0])) {
                isLoopIndex = true;
            }
        } else {
            baseTensor = varName;
        }

        auto subscripts = compRef->arraySubscripts();
        if (subscripts.empty()) {
            // Cast loop index to double for arithmetic compatibility with double constants
            if (isLoopIndex) {
                std::string doubleTensor = builder.makeTensorName("idx_dbl");
                auto* castNode = ctx.graph->add_node();
                castNode->set_op_type("Cast");
                castNode->set_name(doubleTensor + "_Cast");
                castNode->add_input(baseTensor);
                castNode->add_output(doubleTensor);
                auto* toAttr = castNode->add_attribute();
                toAttr->set_name("to");
                toAttr->set_type(onnx::AttributeProto::INT);
                toAttr->set_i(11);  // ONNX TensorProto::DOUBLE
                return doubleTensor;
            }
            return baseTensor;
        }

        return convertSubscripts(baseTensor, subscripts[0]->subscript(), ctx);
    }

    // 5. Array constructor {arrayArguments}
    if (expr->arrayArguments()) {
        auto* arrayArgs = expr->arrayArguments();
        if (arrayArgs->forIndex()) {
            return convertArrayConstructor(arrayArgs, ctx);
        }
        // Handle constant/expression array literals like {1, 2, 3} or {val, val*2}
        return convertArrayLiteral(arrayArgs, ctx);
    }

    // 6. Parenthesized expression
    if (expr->outputExpressionList()) {
        auto outputList = expr->outputExpressionList();
        auto expressions = outputList->expression();
        if (outputList->children.size() > 1) {
            throw std::runtime_error("Tuple used as an expression: " + expr->getText());
        }
        if (!expressions.empty()) {
            std::string tensor = convert(expressions[0], ctx);
            if (expr->arraySubscripts()) {
                for (auto* subscript : expr->arraySubscripts()->subscript()) {
                    if (!isConstValue(subscript->getText())) {
                        throw std::runtime_error("Only constant subscripts are supported on a parenthesized expression: " +
                                                 expr->getText());
                    }
                    int64_t index = std::stoll(subscript->getText()) - 1;
                    tensor = builder.addGather(tensor, builder.addInt64Constant(index), 0);
                }
            }
            return tensor;
        }
    }

    throw std::runtime_error("Unsupported primary expression: " + expr->getText());
}

// The quotient x / y without its fractional part: rounded towards zero
static std::string truncatedQuotient(GraphBuilder& builder, const std::string& x, const std::string& y) {
    std::string quotient = builder.addBinaryOp("Div", x, y);
    return builder.addBinaryOp("Mul", builder.addUnaryOp("Sign", quotient),
                               builder.addUnaryOp("Floor", builder.addUnaryOp("Abs", quotient)));
}

// ifTrue where the condition holds, ifFalse elsewhere
static std::string addWhere(const ConversionContext& ctx, const std::string& condition,
                            const std::string& ifTrue, const std::string& ifFalse) {
    std::string output = ctx.builder().makeTensorName("where");
    auto* node = ctx.graph->add_node();
    node->set_op_type("Where");
    node->set_name(output + "_Where");
    node->add_input(condition);
    node->add_input(ifTrue);
    node->add_input(ifFalse);
    node->add_output(output);
    return output;
}

// -----------------------------------------------------------------------------
// Array of One Value
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertFill(
    basemodelica::BaseModelicaParser::ExpressionContext* valueExpr,
    double constantValue,
    const std::vector<basemodelica::BaseModelicaParser::ExpressionContext*>& sizeExprs,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();

    std::vector<int64_t> shape;
    bool isEmpty = false;
    bool isComputed = false;
    for (auto* sizeExpr : sizeExprs) {
        std::string size = sizeExpr->getText();
        if (size.empty() || size.find_first_not_of("0123456789") != std::string::npos) {
            isComputed = true;
            break;
        }
        shape.push_back(std::stoll(size));
        isEmpty = isEmpty || shape.back() == 0;
    }
    if (isComputed) {
        // A size that is computed in the graph, for example from a parameter: the
        // value is expanded to a shape that is put together from the sizes
        std::vector<std::string> sizes;
        for (auto* sizeExpr : sizeExprs) {
            sizes.push_back(builder.addUnsqueeze(castToInt64(convert(sizeExpr, ctx), ctx), {0}));
        }
        std::string value = valueExpr ? convert(valueExpr, ctx) : builder.addDoubleConstant(constantValue);
        return builder.addBinaryOp("Expand", value, builder.addConcat(sizes, 0));
    }
    if (isEmpty) {
        // No element to give the value to
        return builder.addDoubleZerosConstant(shape);
    }
    std::vector<int64_t> axes(shape.size());
    for (size_t i = 0; i < axes.size(); i++) axes[i] = static_cast<int64_t>(i);
    std::string value = valueExpr ? convert(valueExpr, ctx) : builder.addDoubleConstant(constantValue);
    return builder.addBinaryOp("Tile", builder.addUnsqueeze(value, axes), builder.addInt64ArrayConstant(shape));
}

// The matrix of the same shape with ones on the diagonal and zeros elsewhere
static std::string addEyeLike(const ConversionContext& ctx, const std::string& matrix) {
    std::string output = ctx.builder().makeTensorName("eye");
    auto* node = ctx.graph->add_node();
    node->set_op_type("EyeLike");
    node->set_name(output + "_EyeLike");
    node->add_input(matrix);
    node->add_output(output);
    return output;
}

// The number of dimensions of the argument of a built-in function, which has to be known
static int requireRank(const std::string& name, const std::string& tensor, const std::string& text,
                       const ConversionContext& ctx) {
    int rank = tensorRank(tensor, ctx);
    if (rank < 0) {
        throw std::runtime_error(name + "() is only supported of a variable, whose declaration gives "
                                 "its number of dimensions: " + text);
    }
    return rank;
}

// A tensor of integers as a tensor of doubles, which is what a Modelica Integer is in the graph
static std::string castToDouble(const ConversionContext& ctx, const std::string& tensor) {
    std::string output = ctx.builder().makeTensorName("dbl");
    auto* node = ctx.graph->add_node();
    node->set_op_type("Cast");
    node->set_name(output + "_Cast");
    node->add_input(tensor);
    node->add_output(output);
    auto* toAttr = node->add_attribute();
    toAttr->set_name("to");
    toAttr->set_type(onnx::AttributeProto::INT);
    toAttr->set_i(11);  // ONNX TensorProto::DOUBLE
    return output;
}

// The upper triangle of a matrix, from diagonal k on: zeros elsewhere
static std::string addUpperTriangle(const ConversionContext& ctx, const std::string& matrix, int64_t k) {
    auto builder = ctx.builder();
    std::string diagonal = builder.addInt64Constant(k);
    std::string output = builder.makeTensorName("triu");
    auto* node = ctx.graph->add_node();
    node->set_op_type("Trilu");
    node->set_name(output + "_Trilu");
    node->add_input(matrix);
    node->add_input(diagonal);
    node->add_output(output);
    auto* upperAttr = node->add_attribute();
    upperAttr->set_name("upper");
    upperAttr->set_type(onnx::AttributeProto::INT);
    upperAttr->set_i(1);
    return output;
}

// -----------------------------------------------------------------------------
// Other Built-in Functions
// -----------------------------------------------------------------------------

// The number of arguments that a built-in function takes
static void requireArguments(const std::string& name, size_t given, size_t expected, const std::string& text) {
    if (given != expected) {
        throw std::runtime_error(name + "() takes " + std::to_string(expected) +
                                 (expected == 1 ? " argument: " : " arguments: ") + text);
    }
}

std::string ExpressionConverter::convertBuiltinFunction(
    basemodelica::BaseModelicaParser::PrimaryContext* expr,
    const std::string& name,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();
    std::string text = expr->getText();
    auto args = collectAllFunctionArguments(expr->functionCallArgs()->functionArguments()).positional;

    // div(x, y) is the quotient x / y without its fractional part (MLS 3.7.2)
    if (name == "div") {
        requireArguments(name, args.size(), 2, text);
        return truncatedQuotient(builder, convert(args[0], ctx), convert(args[1], ctx));
    }

    // mod(x, y) = x - floor(x / y) * y (MLS 3.7.2)
    if (name == "mod") {
        requireArguments(name, args.size(), 2, text);
        std::string x = convert(args[0], ctx);
        std::string y = convert(args[1], ctx);
        std::string whole = builder.addUnaryOp("Floor", builder.addBinaryOp("Div", x, y));
        return builder.addBinaryOp("Sub", x, builder.addBinaryOp("Mul", whole, y));
    }

    // rem(x, y) = x - div(x, y) * y (MLS 3.7.2)
    if (name == "rem") {
        requireArguments(name, args.size(), 2, text);
        std::string x = convert(args[0], ctx);
        std::string y = convert(args[1], ctx);
        return builder.addBinaryOp("Sub", x, builder.addBinaryOp("Mul", truncatedQuotient(builder, x, y), y));
    }

    // integer(x) is the largest integer that is not greater than x (MLS 3.7.2)
    if (name == "integer") {
        requireArguments(name, args.size(), 1, text);
        return builder.addUnaryOp("Floor", convert(args[0], ctx));
    }

    // atan2(y, x) is the angle of the point (x, y) (MLS 3.7.3): atan(y / x), moved by pi or
    // -pi for x < 0, and 0 for the origin
    if (name == "atan2") {
        requireArguments(name, args.size(), 2, text);
        std::string y = convert(args[0], ctx);
        std::string x = convert(args[1], ctx);
        std::string zero = builder.addDoubleConstant(0.0);
        std::string pi = builder.addDoubleConstant(std::acos(-1.0));
        std::string minusPi = builder.addDoubleConstant(-std::acos(-1.0));
        std::string angle = builder.addUnaryOp("Atan", builder.addBinaryOp("Div", y, x));
        std::string halfTurn = addWhere(ctx, builder.addBinaryOp("Less", y, zero), minusPi, pi);
        std::string shift = addWhere(ctx, builder.addBinaryOp("Less", x, zero), halfTurn, zero);
        std::string isOrigin = builder.addBinaryOp("And", builder.addBinaryOp("Equal", x, zero),
                                                   builder.addBinaryOp("Equal", y, zero));
        return addWhere(ctx, isOrigin, zero, builder.addBinaryOp("Add", angle, shift));
    }

    // log10(x) is the logarithm of x to the base 10 (MLS 3.7.3)
    if (name == "log10") {
        requireArguments(name, args.size(), 1, text);
        return builder.addBinaryOp("Div", builder.addUnaryOp("Log", convert(args[0], ctx)),
                                   builder.addDoubleConstant(std::log(10.0)));
    }

    // zeros(n1, n2, ...) and ones(n1, n2, ...) are fill(0, n1, n2, ...) and fill(1, n1, n2, ...)
    // (MLS 10.3.3)
    if (name == "zeros" || name == "ones") {
        if (args.empty()) {
            throw std::runtime_error(name + "() takes one or more sizes: " + text);
        }
        return convertFill(nullptr, name == "ones" ? 1.0 : 0.0, args, ctx);
    }

    // identity(n) is the n x n matrix with ones on the diagonal and zeros elsewhere
    // (MLS 10.3.3)
    if (name == "identity") {
        requireArguments(name, args.size(), 1, text);
        return addEyeLike(ctx, convertFill(nullptr, 0.0, {args[0], args[0]}, ctx));
    }

    // diagonal(v) is the square matrix with the elements of the vector v on the diagonal and
    // zeros elsewhere (MLS 10.3.3). The product of v as a column and v as a row has its shape
    if (name == "diagonal") {
        requireArguments(name, args.size(), 1, text);
        std::string v = convert(args[0], ctx);
        std::string row = builder.addUnsqueeze(v, {0});
        std::string square = builder.addBinaryOp("Mul", builder.addUnsqueeze(v, {1}), row);
        return builder.addBinaryOp("Mul", addEyeLike(ctx, square), row);
    }

    // array(A, B, ...) is {A, B, ...} (MLS 10.4.1): the arguments one after the other along a
    // new first dimension
    if (name == "array") {
        if (args.empty()) {
            throw std::runtime_error("array() takes one or more arguments: " + text);
        }
        std::vector<std::string> elements;
        for (auto* arg : args) {
            elements.push_back(builder.addUnsqueeze(convert(arg, ctx), {0}));
        }
        return builder.addConcat(elements, 0);
    }

    // scalar(A) is the one element of an array A with all sizes 1 (MLS 10.3.2)
    if (name == "scalar") {
        requireArguments(name, args.size(), 1, text);
        return builder.addBinaryOp("Reshape", convert(args[0], ctx),
                                   builder.addInt64ArrayConstant(std::vector<int64_t>()));
    }

    // vector(A) is the vector of the elements of an array A that has at most one size other
    // than 1 (MLS 10.3.2)
    if (name == "vector") {
        requireArguments(name, args.size(), 1, text);
        return builder.addBinaryOp("Reshape", convert(args[0], ctx), builder.addInt64ArrayConstant({-1}));
    }

    // matrix(A) is A as a matrix (MLS 10.3.2): a scalar becomes 1 x 1, a vector a column, and
    // of more than two dimensions the first two stay, the others having size 1
    if (name == "matrix") {
        requireArguments(name, args.size(), 1, text);
        std::string array = convert(args[0], ctx);
        int rank = requireRank(name, array, text, ctx);
        if (rank == 0) {
            return builder.addUnsqueeze(array, {0, 1});
        }
        if (rank == 1) {
            return builder.addUnsqueeze(array, {1});
        }
        if (rank == 2) {
            return array;
        }
        // 0 keeps the size of that dimension
        return builder.addBinaryOp("Reshape", array, builder.addInt64ArrayConstant({0, 0}));
    }

    // promote(A, n) is A with dimensions of size 1 added at the end, up to n dimensions
    // (MLS 10.6.3)
    if (name == "promote") {
        requireArguments(name, args.size(), 2, text);
        std::string dimensions = args[1]->getText();
        if (dimensions.empty() || dimensions.find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("Only an integer literal is supported as the number of dimensions of "
                                     "promote(): " + text);
        }
        std::string array = convert(args[0], ctx);
        int rank = requireRank(name, array, text, ctx);
        std::vector<int64_t> axes;
        for (int64_t axis = rank; axis < std::stoll(dimensions); axis++) {
            axes.push_back(axis);
        }
        if (axes.empty()) {
            return array;
        }
        return builder.addUnsqueeze(array, axes);
    }

    // ndims(A) is the number of dimensions of A (MLS 10.3.1): the size of its shape
    if (name == "ndims") {
        requireArguments(name, args.size(), 1, text);
        std::string shape = builder.addUnaryOp("Shape", convert(args[0], ctx));
        std::string rank = builder.addBinaryOp("Reshape", builder.addUnaryOp("Shape", shape),
                                               builder.addInt64ArrayConstant(std::vector<int64_t>()));
        return castToDouble(ctx, rank);
    }

    // size(A, i) is the size of dimension i of A, and size(A) the vector of all its sizes
    // (MLS 10.3.1)
    if (name == "size") {
        if (args.size() != 1 && args.size() != 2) {
            throw std::runtime_error("size() takes an array, and a dimension or not: " + text);
        }
        std::string shape = builder.addUnaryOp("Shape", convert(args[0], ctx));
        if (args.size() == 2) {
            std::string dimension = builder.convertToZeroBasedIndex(castToInt64(convert(args[1], ctx), ctx));
            shape = builder.addGather(shape, dimension, 0);
        }
        return castToDouble(ctx, shape);
    }

    // outerProduct(x, y) is the matrix of the products x[i] * y[j] of two vectors
    // (MLS 10.3.5)
    if (name == "outerProduct") {
        requireArguments(name, args.size(), 2, text);
        return builder.addBinaryOp("Mul", builder.addUnsqueeze(convert(args[0], ctx), {1}),
                                   builder.addUnsqueeze(convert(args[1], ctx), {0}));
    }

    // symmetric(A) is the symmetric matrix with the upper triangle of A (MLS 10.3.5): that
    // triangle, plus the transpose of its part above the diagonal
    if (name == "symmetric") {
        requireArguments(name, args.size(), 1, text);
        std::string matrix = convert(args[0], ctx);
        return builder.addBinaryOp("Add", addUpperTriangle(ctx, matrix, 0),
                                   builder.addTranspose(addUpperTriangle(ctx, matrix, 1), {1, 0}));
    }

    // cross(x, y) is the cross product of two vectors of three elements (MLS 10.3.5):
    // {x[2]*y[3] - x[3]*y[2], x[3]*y[1] - x[1]*y[3], x[1]*y[2] - x[2]*y[1]}
    if (name == "cross") {
        requireArguments(name, args.size(), 2, text);
        std::string x = convert(args[0], ctx);
        std::string y = convert(args[1], ctx);
        std::string next = builder.addInt64ArrayConstant({1, 2, 0});
        std::string previous = builder.addInt64ArrayConstant({2, 0, 1});
        return builder.addBinaryOp("Sub",
            builder.addBinaryOp("Mul", builder.addGather(x, next, 0), builder.addGather(y, previous, 0)),
            builder.addBinaryOp("Mul", builder.addGather(x, previous, 0), builder.addGather(y, next, 0)));
    }

    // skew(x) is the skew-symmetric matrix of a vector of three elements (MLS 10.3.5):
    // {{0, -x[3], x[2]}, {x[3], 0, -x[1]}, {-x[2], x[1], 0}}, taken from {x, -x, 0}
    if (name == "skew") {
        requireArguments(name, args.size(), 1, text);
        std::string x = convert(args[0], ctx);
        std::string elements = builder.addConcat(
            {x, builder.addUnaryOp("Neg", x), builder.addDoubleArrayConstant({0.0})}, 0);
        std::string matrix = builder.addGather(
            elements, builder.addInt64ArrayConstant({6, 5, 1, 2, 6, 3, 4, 0, 6}), 0);
        return builder.addBinaryOp("Reshape", matrix, builder.addInt64ArrayConstant({3, 3}));
    }

    // Not one of these functions
    return "";
}

// -----------------------------------------------------------------------------
// Array Subscripts
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertSubscripts(
    const std::string& baseTensor,
    const std::vector<basemodelica::BaseModelicaParser::SubscriptContext*>& subscriptList,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();

    // Check if any subscript contains a complex expression (not just a constant, loop var, or range)
    bool hasComplexSubscript = false;
    for (auto sub : subscriptList) {
        if (sub->getText() == ":") {
            continue;  // Full slice notation - handled by applySubscripts
        }
        auto subExpr = sub->expression();
        if (!subExpr) continue;

        // Check if it's a range expression (e.g., "2:4")
        if (ParseTreeNavigator::isRangeExpression(subExpr)) {
            // A range of integer literals is handled by applySubscripts
            for (auto* bound : subExpr->expressionNoDecoration()->simpleExpression()->logicalExpression()) {
                if (!isConstValue(bound->getText())) {
                    hasComplexSubscript = true;
                }
            }
            if (hasComplexSubscript) break;
            continue;
        }

        std::string indexText = subExpr->getText();

        // Check if it's a simple loop variable reference
        if (ctx.variableMap && ctx.variableMap->count(indexText) > 0) {
            continue;  // Simple loop var - handled by applySubscripts
        }

        // Check if it's a constant value (number or boolean)
        if (isConstValue(indexText)) {
            continue;  // Static constant - handled by applySubscripts
        }

        // Complex expression (like "3-i") - needs special handling
        hasComplexSubscript = true;
        break;
    }

    if (!hasComplexSubscript) {
        return builder.applySubscripts(baseTensor, subscriptList, ctx.variableMap);
    }

    // Subscripts with a computed index or bound, one after the other. The axis counts the
    // dimensions that stay: an index takes its dimension away, a slice keeps it
    std::string currentTensor = baseTensor;
    int axis = 0;
    for (auto sub : subscriptList) {
        if (sub->getText() == ":") {
            axis++;
            continue;
        }
        auto subExpr = sub->expression();
        if (!subExpr) {
            throw std::runtime_error("Invalid array subscript");
        }

        if (ParseTreeNavigator::isRangeExpression(subExpr)) {
            // first:last, with bounds that are computed in the graph, for example from a
            // parameter. Elements first-1 up to last, last not included, counting from 0
            auto bounds = subExpr->expressionNoDecoration()->simpleExpression()->logicalExpression();
            if (bounds.size() == 3 && bounds[1]->getText() != "1") {
                throw std::runtime_error("Range with a step other than 1: " + subExpr->getText());
            }
            using Arithmetic = basemodelica::BaseModelicaParser::ArithmeticExpressionContext;
            auto* firstExpr = ParseTreeNavigator::findNode<Arithmetic>(bounds.front());
            auto* lastExpr = ParseTreeNavigator::findNode<Arithmetic>(bounds.back());
            if (!firstExpr || !lastExpr) {
                throw std::runtime_error("Unsupported range: " + subExpr->getText());
            }
            std::string first = builder.convertToZeroBasedIndex(
                castToInt64(convertArithmeticExpression(firstExpr, ctx), ctx));
            std::string last = castToInt64(convertArithmeticExpression(lastExpr, ctx), ctx);
            currentTensor = builder.addComputedSlice(currentTensor,
                                                     builder.addUnsqueeze(first, {0}),
                                                     builder.addUnsqueeze(last, {0}),
                                                     axis);
            axis++;
            continue;
        }

        // Convert from 1-based Modelica to 0-based ONNX
        std::string index0Based = builder.convertToZeroBasedIndex(castToInt64(convert(subExpr, ctx), ctx));

        // Use Gather to index the array
        currentTensor = builder.addGather(currentTensor, index0Based, axis);
    }
    return currentTensor;
}

// -----------------------------------------------------------------------------
// Derivative Function Call
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertDerCall(
    basemodelica::BaseModelicaParser::PrimaryContext* expr,
    const ConversionContext& ctx) {

    auto funcCallArgs = expr->functionCallArgs();
    if (!funcCallArgs) {
        throw std::runtime_error("der() requires an argument");
    }

    auto funcArgs = funcCallArgs->functionArguments();
    if (!funcArgs) {
        throw std::runtime_error("der() requires an argument");
    }

    auto argExpr = funcArgs->expression();
    if (!argExpr) {
        throw std::runtime_error("der() argument is missing");
    }

    auto builder = ctx.builder();

    // der(x) is the input der(x), der(x[i]) an element of it
    auto* stateRef = ParseTreeNavigator::derStateReference(expr);
    if (stateRef && ctx.derivativeInputs) {
        std::string varName = ParseTreeNavigator::stateName(stateRef);
        std::string derInputName = "der(" + varName + ")";

        if (ctx.derivativeInputs->find(derInputName) == ctx.derivativeInputs->end()) {
            std::vector<std::string> dimensions;
            const Variable* var = ctx.info.findVariable(varName);
            if (var) {
                dimensions = var->dimensions;
            }
            (*ctx.derivativeInputs)[derInputName] = dimensions;
        }

        auto subscripts = stateRef->arraySubscripts();
        if (subscripts.empty()) {
            return derInputName;
        }
        return convertSubscripts(derInputName, subscripts[0]->subscript(), ctx);
    }

    // Complex expression derivative: create a Der node
    std::string inputTensor = convert(argExpr, ctx);
    std::string outputTensor = builder.makeTensorName();

    auto* node = ctx.graph->add_node();
    node->set_op_type("Der");
    node->set_domain("lacemodelica");
    node->set_name("Der_" + std::to_string(ctx.nodeCounter));
    node->add_input(inputTensor);
    node->add_output(outputTensor);

    return outputTensor;
}

// -----------------------------------------------------------------------------
// User Function Call
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertUserFunctionCall(
    const std::string& funcName,
    basemodelica::BaseModelicaParser::PrimaryContext* expr,
    const Function* func,
    const ConversionContext& ctx) {

    auto funcCallArgs = expr->functionCallArgs();
    auto funcArgs = funcCallArgs->functionArguments();

    // Collect all arguments (positional and named) and resolve to correct order
    auto allArgs = collectAllFunctionArguments(funcArgs);
    auto arguments = resolveArgumentOrder(allArgs, func);

    std::vector<std::string> argTensors;
    for (size_t i = 0; i < arguments.size(); i++) {
        argTensors.push_back(convert(arguments[i], ctx));
    }

    auto builder = ctx.builder();
    std::string outputTensor = builder.makeTensorName();

    auto* node = ctx.graph->add_node();
    node->set_op_type(funcName);
    node->set_domain("lacemodelica");
    node->set_name(funcName + "_call_" + std::to_string(ctx.nodeCounter));

    for (const auto& argTensor : argTensors) {
        node->add_input(argTensor);
    }
    node->add_output(outputTensor);

    return outputTensor;
}

// -----------------------------------------------------------------------------
// Multi-Output Function Call
// -----------------------------------------------------------------------------

std::vector<std::string> ExpressionConverter::convertMultiOutput(
    antlr4::ParserRuleContext* expr,
    const ConversionContext& ctx,
    size_t expectedOutputCount) {

    auto primaryCtx = ParseTreeNavigator::findPrimary(expr);

    if (!primaryCtx || !primaryCtx->componentReference() || !primaryCtx->functionCallArgs()) {
        throw std::runtime_error("Multi-output expression must be a function call");
    }

    auto compRef = primaryCtx->componentReference();
    std::string funcName = stripQuotes(compRef->IDENT(0)->getText());

    const Function* func = ctx.info.findFunction(funcName);
    if (!func) {
        throw std::runtime_error("Function not found: " + funcName);
    }

    if (func->outputs.size() != expectedOutputCount) {
        throw std::runtime_error("Function " + funcName + " has " + std::to_string(func->outputs.size()) +
                               " outputs, expected " + std::to_string(expectedOutputCount));
    }

    auto funcCallArgs = primaryCtx->functionCallArgs();
    auto funcArgs = funcCallArgs->functionArguments();
    if (!funcArgs) {
        throw std::runtime_error("Function " + funcName + " requires arguments");
    }

    // Collect all arguments (positional and named) and resolve to correct order
    auto allArgs = collectAllFunctionArguments(funcArgs);
    auto arguments = resolveArgumentOrder(allArgs, func);

    std::vector<std::string> argTensors;
    for (size_t i = 0; i < arguments.size(); i++) {
        argTensors.push_back(convert(arguments[i], ctx));
    }

    auto* node = ctx.graph->add_node();
    node->set_op_type(funcName);
    node->set_domain("lacemodelica");
    node->set_name(funcName + "_call_" + std::to_string(ctx.nodeCounter));

    for (const auto& argTensor : argTensors) {
        node->add_input(argTensor);
    }

    std::vector<std::string> outputTensors;
    for (size_t i = 0; i < expectedOutputCount; i++) {
        std::string outputTensor = "tensor_" + std::to_string(ctx.nodeCounter++);
        node->add_output(outputTensor);
        outputTensors.push_back(outputTensor);
    }

    return outputTensors;
}

// -----------------------------------------------------------------------------
// Array Constructor
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertArrayConstructor(
    basemodelica::BaseModelicaParser::ArrayArgumentsContext* arrayArgs,
    const ConversionContext& ctx) {

    // This function only handles array comprehensions: {expr for i in 1:n}
    // Regular array literals are handled by convertArrayLiteral
    if (!arrayArgs->forIndex()) {
        throw std::runtime_error("Array literal without comprehension not supported in expressions");
    }

    auto expressions = arrayArgs->expression();
    if (expressions.empty()) {
        throw std::runtime_error("Array comprehension requires a body expression");
    }
    return convertArrayComprehension(expressions[0], arrayArgs->forIndex(), ctx);
}

std::string ExpressionConverter::convertArrayLiteral(
    basemodelica::BaseModelicaParser::ArrayArgumentsContext* arrayArgs,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();
    auto expressions = arrayArgs->expression();

    if (expressions.empty()) {
        throw std::runtime_error("Empty array literal");
    }

    // Check if all elements are pure constant values (numbers).
    // If so, create a constant tensor directly - more efficient than concat.
    bool allConstant = true;
    std::vector<double> constantValues;
    for (auto* expr : expressions) {
        std::string exprText = expr->getText();
        if (!isConstValue(exprText)) {
            allConstant = false;
            break;
        }
        try {
            constantValues.push_back(std::stod(exprText));
        } catch (...) {
            allConstant = false;
            break;
        }
    }
    if (allConstant) {
        return builder.addDoubleArrayConstant(constantValues);
    }

    // Convert and unsqueeze each element/row, then concat along axis 0
    // Works for both 1D {a, b, c} and 2D {{a, b}, {c, d}} cases
    std::vector<std::string> tensors;
    for (auto* expr : expressions) {
        std::string tensor = convert(expr, ctx);
        // Unsqueeze to add leading dimension: scalar->[1] or row->[1,n]
        tensors.push_back(builder.addUnsqueeze(tensor, {0}));
    }

    return builder.addConcat(tensors, 0);
}

// -----------------------------------------------------------------------------
// Array Comprehension
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertArrayComprehension(
    basemodelica::BaseModelicaParser::ExpressionContext* bodyExpr,
    basemodelica::BaseModelicaParser::ForIndexContext* forIndex,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();
    ForLoopRange range = parseForLoopRangeFromIndex(forIndex);

    // Create common loop structure
    auto loop = createForLoopBase(ctx.graph, builder, range, "comprehension");
    auto bodyBuilder = loop.makeBodyBuilder(builder);

    // Create variable map with loop variable
    std::map<std::string, std::string> bodyVarMap;
    if (ctx.variableMap) {
        bodyVarMap = *ctx.variableMap;
    }
    bodyVarMap[range.loopVar] = loop.loopVarTensor;

    // Create context for body expression
    ConversionContext bodyCtx = ctx.withGraph(loop.bodyGraph);
    bodyCtx.variableMap = &bodyVarMap;
    bodyCtx.tensorPrefix = loop.loopNodeName + "_";

    // Convert body expression
    std::string bodyResultTensor = convert(bodyExpr, bodyCtx);

    // Unsqueeze to make it [1] shape for scan output
    std::string unsqueezedResult = bodyBuilder.addUnsqueeze(bodyResultTensor, {0});

    // Add scan output (accumulated across iterations)
    std::string scanOutputName = loop.loopNodeName + "_scan_out";
    auto* scanOutput = loop.bodyGraph->add_output();
    scanOutput->set_name(scanOutputName);
    auto* scanOutType = scanOutput->mutable_type()->mutable_tensor_type();
    scanOutType->set_elem_type(onnx::TensorProto::DOUBLE);
    scanOutType->mutable_shape()->add_dim()->set_dim_value(1);

    // Identity to connect body result to scan output
    auto* identityNode = loop.bodyGraph->add_node();
    identityNode->set_op_type("Identity");
    identityNode->set_name(loop.loopNodeName + "_scan_identity");
    identityNode->add_input(unsqueezedResult);
    identityNode->add_output(scanOutputName);

    // Add loop output (scan outputs become array)
    std::string loopOutputTensor = loop.loopNodeName + "_result";
    loop.loopNode->add_output(loopOutputTensor);

    // Squeeze the result from [n, 1] to [n]
    // Create axes constant before Squeeze node for correct topological order
    std::string axesTensor = builder.addInt64ArrayConstant({1});
    std::string squeezedResult = builder.makeTensorName("array_result");
    auto* squeezeNode = ctx.graph->add_node();
    squeezeNode->set_op_type("Squeeze");
    squeezeNode->set_name(squeezedResult + "_Squeeze");
    squeezeNode->add_input(loopOutputTensor);
    squeezeNode->add_input(axesTensor);
    squeezeNode->add_output(squeezedResult);

    return squeezedResult;
}

// -----------------------------------------------------------------------------
// Reduction Expression
// -----------------------------------------------------------------------------

std::string ExpressionConverter::convertReductionExpression(
    const std::string& reductionOp,
    basemodelica::BaseModelicaParser::ExpressionContext* bodyExpr,
    basemodelica::BaseModelicaParser::ForIndexContext* forIndex,
    const ConversionContext& ctx) {

    auto builder = ctx.builder();
    ForLoopRange range = parseForLoopRangeFromIndex(forIndex);

    // Initial accumulator value (0 for sum, 1 for product) - must be before loop node
    std::string initAccumTensor;
    if (reductionOp == "sum") {
        initAccumTensor = builder.addDoubleConstant(0.0);
    } else if (reductionOp == "product") {
        initAccumTensor = builder.addDoubleConstant(1.0);
    } else {
        throw std::runtime_error("Unknown reduction operation: " + reductionOp);
    }

    // Create common loop structure
    auto loop = createForLoopBase(ctx.graph, builder, range, "reduce_" + reductionOp);
    auto bodyBuilder = loop.makeBodyBuilder(builder);

    // Add loop-carried accumulator input
    loop.loopNode->add_input(initAccumTensor);

    // Add accumulator input to body graph
    std::string accumInputName = loop.loopNodeName + "_accum_in";
    auto* accumInput = loop.bodyGraph->add_input();
    accumInput->set_name(accumInputName);
    auto* accumInputType = accumInput->mutable_type()->mutable_tensor_type();
    accumInputType->set_elem_type(onnx::TensorProto::DOUBLE);
    accumInputType->mutable_shape();  // Scalar

    // Create variable map with loop variable
    std::map<std::string, std::string> bodyVarMap;
    if (ctx.variableMap) {
        bodyVarMap = *ctx.variableMap;
    }
    bodyVarMap[range.loopVar] = loop.loopVarTensor;

    // Create context for body expression
    ConversionContext bodyCtx = ctx.withGraph(loop.bodyGraph);
    bodyCtx.variableMap = &bodyVarMap;
    bodyCtx.tensorPrefix = loop.loopNodeName + "_";

    // Convert body expression
    std::string bodyResultTensor = convert(bodyExpr, bodyCtx);

    // Apply reduction operation: accum_out = accum_in op body_result
    std::string onnxOp = (reductionOp == "sum") ? "Add" : "Mul";
    std::string accumOutputTensor = bodyBuilder.addBinaryOp(onnxOp, accumInputName, bodyResultTensor);

    // Add accumulator output to body
    std::string accumOutputName = loop.loopNodeName + "_accum_out";
    auto* accumOutput = loop.bodyGraph->add_output();
    accumOutput->set_name(accumOutputName);
    auto* accumOutputType = accumOutput->mutable_type()->mutable_tensor_type();
    accumOutputType->set_elem_type(onnx::TensorProto::DOUBLE);
    accumOutputType->mutable_shape();  // Scalar

    // Identity to connect to output
    auto* identityNode = loop.bodyGraph->add_node();
    identityNode->set_op_type("Identity");
    identityNode->set_name(loop.loopNodeName + "_accum_identity");
    identityNode->add_input(accumOutputTensor);
    identityNode->add_output(accumOutputName);

    // Add loop output (final accumulator value)
    std::string loopOutputTensor = loop.loopNodeName + "_result";
    loop.loopNode->add_output(loopOutputTensor);

    return loopOutputTensor;
}

} // namespace lacemodelica
