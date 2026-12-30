"""Domain-independent bounded agent execution contracts."""

from .contracts import (
    AgentState,
    DecisionAction,
    EvidenceReference,
    ExecutionContext,
    ExecutionStatus,
    PlannedAction,
    ResourceBudget,
    ToolContract,
    ToolFailure,
    ToolResult,
)
from .controller import ExecutionController, ExecutionTrace
from .decision_policy import ConservativePolicy, Decision, DecisionPolicy
from .evaluation import (
    CostMatrix,
    FailureSeverity,
    InvestigationEvaluation,
    aggregate_investigations,
)
from .investigator import InvestigationResult, InvestigationStrategy, Investigator, load_corpus
from .orchestration_contracts import (
    AgentHandoff,
    InvestigationState,
    OrchestrationResult,
    SharedResourceBudget,
    SpecialistInput,
    SpecialistOutput,
    SpecialistRole,
    TraceEvent,
)
from .providers import (
    DeterministicProvider,
    LLMProvider,
    LocalProcessProvider,
    LocalProviderError,
    OllamaProvider,
    ProviderRequest,
    ProviderResponse,
)
from .tools import ToolRegistry
from .validation import AgentReport, DecisionReport, EvidenceValidator, ValidatedClaim

__all__ = [
    "AgentState",
    "DecisionAction",
    "EvidenceReference",
    "ExecutionContext",
    "ExecutionStatus",
    "ExecutionController",
    "ExecutionTrace",
    "InvestigationResult",
    "InvestigationStrategy",
    "Investigator",
    "load_corpus",
    "ConservativePolicy",
    "Decision",
    "DecisionPolicy",
    "CostMatrix",
    "FailureSeverity",
    "InvestigationEvaluation",
    "aggregate_investigations",
    "DeterministicProvider",
    "LLMProvider",
    "LocalProcessProvider",
    "LocalProviderError",
    "OllamaProvider",
    "ProviderRequest",
    "ProviderResponse",
    "PlannedAction",
    "ResourceBudget",
    "ToolContract",
    "ToolFailure",
    "ToolRegistry",
    "ToolResult",
    "AgentReport",
    "DecisionReport",
    "EvidenceValidator",
    "ValidatedClaim",
    "AgentHandoff",
    "InvestigationState",
    "OrchestrationResult",
    "SharedResourceBudget",
    "SpecialistInput",
    "SpecialistOutput",
    "SpecialistRole",
    "TraceEvent",
]
