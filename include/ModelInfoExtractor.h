// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Joris Gillis, YACODA

#pragma once

#include "BaseModelicaParser.h"
#include "ModelInfo.h"
#include <set>

namespace lacemodelica {

class ModelInfoExtractor {
public:
    ModelInfo extract(basemodelica::BaseModelicaParser::BaseModelicaContext* tree, const std::string& sourceFile = "");

private:
    ModelInfo info;
    std::string sourceFile;
    std::set<std::string> derivativeCalls;  // Track der() calls
    std::map<std::string, std::vector<Variable>> recordDefinitions;  // Record type -> field variables
    std::vector<Equation> fixedStartEquations;  // x = start for fixed = true with an expression as start

    void extractPackageAndModelName(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractRecordDefinitions(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractEnumDefinitions(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractGlobalConstants(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractVariables(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractEquations(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void extractFunctions(basemodelica::BaseModelicaParser::BaseModelicaContext* ctx);
    void identifyDerivatives();

    void processEquation(basemodelica::BaseModelicaParser::EquationContext* equation, std::vector<Equation>& target);

    // Add the state of each der() call in a parse tree to derivativeCalls
    void scanForDerivativeCalls(antlr4::tree::ParseTree* tree);

    // Make each parameter that a parse tree reads in a bound of a range subscript, in a size of
    // an array such as that of fill() or in the number of values of linspace() a structural
    // parameter: its value decides how many elements there are. isSize tells that the tree is
    // part of such a bound or size
    void markStructuralParameters(antlr4::tree::ParseTree* tree, bool isSize);

    // Helper to find named attribute in modification's class modification argument list
    void extractDelays(antlr4::tree::ParseTree* tree);
    antlr4::tree::ParseTree* findModificationAttribute(basemodelica::BaseModelicaParser::ModificationContext* ctx, const std::string& attrName);

    std::string extractStartValue(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    std::string extractMinValue(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    std::string extractMaxValue(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    antlr4::ParserRuleContext* extractBindingContext(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    antlr4::ParserRuleContext* extractMinContext(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    antlr4::ParserRuleContext* extractMaxContext(basemodelica::BaseModelicaParser::ModificationContext* ctx);
    bool isConstExpression(const std::string& expr);
    std::string variableInitial(const Variable& var);
    void applyFixedStart(Variable& var, antlr4::ParserRuleContext* startContext);
    std::string extractDescription(basemodelica::BaseModelicaParser::CommentContext* ctx);
    std::vector<std::string> extractDimensions(basemodelica::BaseModelicaParser::DeclarationContext* ctx);
};

} // namespace lacemodelica
