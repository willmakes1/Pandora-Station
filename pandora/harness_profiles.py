"""Human-readable graph projections of the real runtime controls.

Core connectors describe code, not an alternative hidden scheduler. Attribute
edits use normal settings; each request still freezes its own settings snapshot.
"""
from copy import deepcopy
import sys
from .cache import is_dory_model, is_dory_q4_model, QWEN4_IQ4_XS_ID
from .config import (DORY_LOOP_CHOICES, DORY_LOOPS_DEFAULT, validate_dory_loops,
                     DORY_DRAFT_TOKEN_CHOICES, DORY_DRAFT_TOKENS_DEFAULT, validate_dory_draft_tokens,
                     DORY_DRAFT_WINDOW_CHOICES, DORY_DRAFT_WINDOW_MAX_DEFAULT, validate_dory_draft_window_max,
                     DORY_PARALLEL_WINDOW_CHOICES, DORY_PARALLEL_WINDOW_DEFAULT, validate_dory_parallel_window,
                     LLAMA_BATCH_CHOICES, LLAMA_QWEN4_DEFAULTS, validate_llama_setting, validate_llama_qwen4,
                     FCM_DEFAULTS, FCM_BOUNDS, validate_fcm_setting, validate_fcm_settings,
                     QWEN4_MTP_DEPTH_CHOICES, STRATA_PREFILL_CHOICES, STRATA_VISION_TOKEN_BOUNDS,
                     validate_strata_shared_lanes, validate_strata_lane_budget, validate_strata_lane_version,
                     STRATA_VISION_TOKEN_DEFAULT, validate_qwen4_mtp_depth, validate_strata_prefill,
                     validate_strata_vision_tokens, validate_dory_draft_modes, DORY_LANES_DEFAULT, DORY_LOOKAHEAD_DEFAULT)
from .limits_policy import WORKING_MEMORY_DEFAULTS, WORKING_MEMORY_MAX, validate_working_memory

_VISION_TOKEN_FIELDS = ('agent_strata_vision_min_tokens', 'agent_strata_vision_max_tokens')
LEGACY_QWEN_LANE_SETTINGS = frozenset({'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget'})

GROUPS = (
 ('conversation', 'Conversation', 'Receive a user request and compose the current persona and tools.',
  ('system_prompt_override_enabled', 'system_prompt_override', 'conversation_tool_instruction', 'conversation_tools_enabled')),
 ('user_updates', 'User updates', 'Queue text for the active task without cancelling inference or an executing tool. '
  'At a safe boundary, include updates in goal review and action planning with the original goal and completed receipts. '
  'Pending updates persist locally; Updates opens their status and text. This host mechanism grants no permissions '
  'and does not feed ARC trials. Its boundary order is code, not an editable scheduler.', ()),
 ('memory', 'Working memory', 'Retrieve relevant local evidence. Full records remain searchable. '
  'Adjust automatic recall in Limits & Context → Working memory.',
  ('memory_context_enabled', 'memory_instruction', 'memory_buffer_pool_mib', 'memory_ram_enabled', 'memory_ram_checkpoint_seconds')),
 ('reasoning', 'Reasoning',
  'The shared decision loop reviews recent project results. '
  'It flags repetition and conflicting outcomes. The model can preview a sequence against saved results without running any steps. '
  'Available context can reduce the requested reasoning budget.',
  ('enable_thinking', 'agent_context', 'agent_reasoning_budget', 'agent_route_reasoning_budget', 'agent_lookup_reasoning_budget', 'agent_routine_reasoning_effort', 'agent_max_tokens', 'agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p', 'agent_native_threads', 'agent_native_batch_threads')),
 ('limits', 'Limits & context', 'Shared optional character/page budgets for reads, context excerpts and tool prose. '
  'Within character limits, omitted keys use defaults, positive values customize a cap, and 0 removes that optional cap. '
  'Working memory adapts automatic recall to the available context, up to the selected counts. '
  'Qwen4 on Strata uses separate minimum and maximum tokens per image. '
  'Model context, transport guards, identifiers and required fields remain validated. '
  'Use Kanban More → Limits & context for labeled controls. This policy adds no inference stage.',
  ('character_limits', 'workspace_read_chars', *WORKING_MEMORY_DEFAULTS, *_VISION_TOKEN_FIELDS)),
 ('runtime', 'Runtime and cache', 'Resident model routing and prefix reuse. Model/runtime changes apply on the next load; trials keep their snapshot.',
  ('agent_strata_prompt_cache', 'agent_strata_prefill', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib', 'agent_qwen4_engine',
   'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_strata_qwen4_coordinated',
   'agent_qwen4_mtp_depth', *LLAMA_QWEN4_DEFAULTS,
   'agent_reasoning_effort', 'dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window',
   'agent_model_engines', 'agent_gpu_layers')),
 ('fast_controller', 'Fast controller',
  'Optional local controller on its own device (CPU by default). The main reasoner delegates bounded assignments '
  'or selects tool arguments for the controller to fill. Planning, reviews and durable memory stay with the main reasoner. '
  'Off uses the main reasoner alone. Existing trials retain their saved mode.', tuple(FCM_DEFAULTS)),
 ('tools', 'Validate and execute', 'Validate arguments, preserve sandbox permissions, then record actual tool receipts.',
  ('reflection_allow_skills', 'reflection_allow_learning', 'reflection_allow_research', 'reflection_allow_images', 'reflection_allow_knowledge', 'agent_reusable_lessons_enabled', 'agent_improvement_mode')),
 ('assessment', 'Self-assessment', 'Review saved goals and results and choose eligible work. User-parked or archived tasks require explicit reopening; reset retires older task requests while preserving knowledge. These lifecycle checks are code, not editable prompt permissions. A graph edit does not start a task.',
  ('reflection_enabled', 'autonomous_decisions', 'reflection_instruction', 'reflection_idle_seconds', 'reflection_interval_seconds', 'reflection_max_cycles_per_hour', 'reflection_max_images_per_hour')),
 ('read_continuation', 'Continue a saved read',
  'After a successful pinned public-source read, a compact model choice can request its next page without regenerating known arguments. '
  'The agent may decline and return to normal planning. New user input, changed goals, errors, raw JSON fragments and unpinned sources use normal planning. '
  'The original receipt and current agenda are checked again; schema, permissions and cancellation checks still apply. '
  'On supported Qwen runtimes this narrow choice uses the configurable routine-thinking effort and budget; substantive research and edits retain their main reasoning settings. '
  'Pinned responses remain in bounded RAM; after eviction/restart acquire a fresh snapshot explicitly. This is a code mechanism, not an editable scheduler.', ()),
 ('visual_frame', 'Frame / optional observer',
  'Capture the current public image and available controls. Native vision reads it directly; an explicitly selected observer can produce an unverified structured description for a text reasoner. '
  'Selected image pairs include compact pixel-change locations for closer inspection. An adjacent exact reference can reuse a validated description; both images remain visible and the observer can replace that description. Current evidence is always read afresh. '
  'The observer describes before/after appearance and position; unresolved differences stay uncertain. These descriptions remain model interpretation. '
  'Reference images are included only when selected by the visual workflow. Model selection, observer and trial configuration remain in Trials.', ()),
 ('visual_evidence', 'Scoped evidence and recall',
  'Read the current session ledger: observation identities, cited conclusions, belief dependencies, working memory and recent batch feedback. '
  'Recent model-authored intent and its premises are prioritized alongside explicit references; the host does not decide which claims are true. '
  'Notes carry current understanding, useful findings, open questions and intent. A short same-session history keeps earlier notes readable without promoting them to current facts. '
  'A just-expired observation finding is shown once with its original revision; the model can explicitly keep a useful finding for the session. '
  'Automatic prediction-review references stay in separate status cards, so historical premises cannot evict the current focus. '
  'Explicit recall retrieves a selected page without moving the environment. Text conclusions can be reused without re-analyzing archived images. '
  'Fresh benchmark inputs stay isolated from unrelated Kuzu memories; trial outputs can be published through the separate output bridge.', ()),
 ('visual', 'Visual decision',
  'The shared decision loop reviews actions and images from this session. '
  'The model can act, recall evidence, revise beliefs or preview a sequence against observed transitions. '
  'A preview stops at unknown or conflicting results and never moves the environment. '
  'Eligible memory follow-ups on an unchanged observation use a smaller request and the configured routine-thinking policy. '
  'A repeated transition that matches its projection may use lower reasoning effort. Conflicts restore configured effort. '
  'Compact shortens instructions. Both layouts keep the same actions and scoring. Existing trials retain their saved settings.',
  ('visual_trial_workflow', 'enable_thinking', 'agent_reasoning_budget')),
 ('visual_predict', 'Predict',
  'Optionally state the observable result expected from the selected actions and cite the beliefs it depends on. '
  'The host binds this public model prediction to the accepted decision and its evidence; it does not verify the expectation.', ()),
 ('visual_validation', 'Validate / format repair',
  'Check completed public JSON against its exact schema, then validate actions and evidence references semantically before execution. '
  'Strata presents supported schemas with shared rules factored out of repeated alternatives; the original full schema remains authoritative for validation. '
  'Unambiguous response framing and safe punctuation repairs run locally without changing values. Eligible remaining formatting failures can use a text-only thinking-off repair which must preserve all data values. '
  'Eligible enum mistakes can receive one isolated thinking-off correction of the reported fields; actions and references are protected and all checks run afterward. '
  'Memory commits are atomic by default. An explicit independent declaration can defer invalid optional memory writes while unchanged, separately validated actions proceed. New aliases or revised-premise dependencies prevent splitting. '
  'Deferred notes and writes remain uncommitted drafts in the decision archive; they are not facts, accepted notes or replay instructions. '
  'Missing decisions or unknown actions cannot be invented by the formatter; unresolved errors return diagnostics without moving the environment.', ()),
 ('visual_actions', 'Act / checkpoint / feedback',
  'Before acting, check the proposed sequence against known paths in this session. This predicts only the observed prefix and never changes a choice. '
  'Execute validated actions in order through the normal environment adapter. Keep actual results, executed-prefix counts and before/after evidence. '
  'Stop the sequence at cancellation, terminal state, changed controls or a stage transition; observe again before continuing. '
  'Update the session ledger and benchmark receipts, then return to the next observation. No puzzle solution or move sequence is supplied by this graph.', ()),
 ('visual_compare', 'Compare expected / observed',
  'Show where pixels changed, repeated local changes and previous paths alongside the actual images. '
  'Repeated operations remain visible even when frames differ. Localized repetition receives a focused check in the current decision, not an extra inference. '
  'Review the current prediction and conflicts affecting active premises. Older records stay searchable. '
  'The model can report matched, mismatched or uncertain and cite the earlier decision. Its outcome report remains unverified; '
  'host pixel matches confirm only the predicted pixel-change boolean, never the full expected effect or goal progress.', ()),
 ('visual_reconsider', 'Update understanding',
  'Compare the latest outcome with saved understanding in the current decision. Retain useful findings, revise conflicts and identify the next missing evidence. '
  'Projects and visual tasks share this editable guidance. Notes retain compact understanding; structured beliefs add evidence and revision tracking when useful. '
  'The model chooses actions up to the next needed observation. Intentional repetition remains allowed. This adds no separate inference or host-authored conclusions.', ()),
 ('web_gate', 'Operator web permissions',
  'Web access is off by default. The operator controls allowed HTTPS sites and a separate interaction permission in Settings. '
  'Every request and redirect is checked; profile imports and agent tools cannot grant these permissions.', ()),
 ('web_observe', 'Observe website',
  'Open a dedicated browser, inspect paged visible text and current element IDs, and optionally analyze the screenshot through the selected vision route. '
  'Website content is untrusted data. The operator can view, pause or stop this browser.', ()),
 ('web_act', 'Browser action / receipt',
  'Act only on current observed elements with operator permission. Credential references are filled by the host for the bound site; secrets are not tool arguments. '
  'Return the actual action receipt even if a subsequent visual review fails. Observe the changed page before choosing the next step.', ()),
)
STAGE_TEMPLATES = {'conversation': 'conversation', 'memory': 'memory', 'reasoning': 'reasoning',
                   'runtime': 'strata', 'tools': 'schema', 'assessment': 'reflection', 'limits': 'limits_policy',
                   'visual_frame': 'observer', 'visual_evidence': 'visual_evidence',
                   'visual': 'visual_decision', 'visual_validation': 'structured_response',
                   'visual_actions': 'visual_interaction', 'visual_predict': 'visual_predictions',
                   'visual_compare': 'visual_predictions', 'visual_reconsider': 'working_record',
                   'web_gate': 'agent_web_policy', 'web_observe': 'browser_tools', 'web_act': 'workspace_registry'}
VISUAL_POSITIONS = {
 'conversation': [0, 0], 'user_updates': [-310, 0], 'memory': [310, 0], 'reasoning': [620, 0],
 'read_continuation': [-310, 230],
 'runtime': [0, 230], 'tools': [310, 230], 'assessment': [620, 230],
 'limits': [930, 230],
 'visual_frame': [0, 570], 'visual_evidence': [310, 570], 'visual_compare': [620, 570],
 'visual_reconsider': [930, 570], 'visual': [1240, 570],
 'visual_predict': [1240, 800], 'visual_validation': [930, 800], 'visual_actions': [620, 800],
 'web_gate': [0, 1080], 'web_observe': [310, 1080], 'web_act': [620, 1080],
}
DESCRIPTIONS = {
 'agent_reusable_lessons_enabled': 'Allow evidence-linked lesson promotion. Existing lessons remain readable; normal knowledge and learning permissions still apply.',
 'agent_improvement_mode': 'Helper experiments: off disables agent experiments; propose permits tests but reserves adoption to you; automatic retains guarded adoption and rollback. Existing grants still apply.',
 'visual_trial_workflow': 'Prompt layout for new visual/ARC trial batches. Compact reduces repeated instructions; Standard preserves the previous layout. '
                          'Neither changes the model, thinking policy, scoring, game rules or other agent workflows. No game hints are added.',
 'reflection_instruction': 'Existing editable self-assessment instruction. Applies at the next assessment; excluded from isolated visual trials.',
 'system_prompt_override': 'Existing editable persona system prompt, used only when exact override is enabled. Sandbox and tool validators remain authoritative.',
 'agent_context': 'Requested total context tokens shared by input, reasoning and final output. The selected model/runtime may impose a lower supported maximum.',
 'character_limits': 'Shared optional character caps. Omit a key for Default, set a positive integer for Custom, or 0 for Off. '
                     'Model context, structural schemas and resource limits remain. Agent Config provides the same labeled editor.',
 'workspace_read_chars': 'Legacy workspace page default, retained for existing settings. An explicit workspace_read_chars entry inside character_limits takes precedence.',
 'working_memory_details': 'Maximum number of relevant beliefs recalled in detail. Saved records stay available.',
 'working_memory_conclusions': 'Maximum number of additional supported findings recalled in brief. Set to 0 to omit them.',
 'agent_reasoning_budget': 'Requested thinking-token ceiling, not a target. The runtime can reduce it to preserve final-answer room.',
 'agent_route_reasoning_budget': 'Thinking ceiling for choosing the next action/tool. The smaller of this value, the overall thinking budget and available output room applies; the model may finish early.',
 'agent_lookup_reasoning_budget': 'Thinking ceiling for routine lookup arguments, read continuations and tool confirmations. The overall thinking budget and available output room remain upper bounds.',
 'agent_routine_reasoning_effort': 'Effort mode in Agent Config → Basic. Inherit means User setting only. Routine levels are capped by the main level. For fixed Dory loops, Basic shows Routine thinking: Off skips thinking on eligible routine steps without changing depth; On follows the main thinking switch. Dory Auto maps Off to 1 loop. Token limits still apply.',
 'agent_max_tokens': 'Output-token ceiling. Zero uses the runtime remaining-context policy, not infinite memory.',
 'agent_strata_prompt_cache': 'Reuse matching prompt prefixes in Strata. Disabled means checkpoint spacing has no effect. Changing this requires the next worker load.',
 'agent_strata_prefill': 'Qwen4 on Strata processes this many prompt tokens per batch. Larger batches can need more GPU memory. Cache checkpoint spacing is separate.',
 'agent_strata_vision_gpu_device': 'Image encoder for the selected model. Qwen4 shares this choice across Strata and GPU-backed llama.cpp on Windows. Native CPU runs and macOS use CPU vision.',
 'agent_strata_vision_min_tokens': 'Qwen4 on Strata only. Raise the minimum to encode small pictures in more detail. This uses more context.',
 'agent_strata_vision_max_tokens': 'Qwen4 on Strata only. Higher image caps can use more GPU memory. Keep this at or above the minimum.',
 'enable_thinking': 'Allow model reasoning for decisions. Routine retrieval and syntax-only repairs can use the cheaper request-local policy.',
 'reflection_max_cycles_per_hour': 'Zero means no configured hourly cap; this does not bypass explicit Pause or sandbox permissions.',
 'agent_qwen4_mtp': 'Use the cached Qwen4 draft head with native llama.cpp.',
 'agent_strata_qwen4_mtp': 'Requires a local Qwen4 draft pack and extra GPU memory. Prepare once with python scripts/prepare_strata_mtp.py.',
 'agent_strata_qwen4_dflash2': 'Use local DFlash2 and the latest verified core for Qwen4 IQ4_XS on Strata. MTP and the expert helper stay inactive while enabled.',
 'agent_strata_qwen4_coordinated': 'Experimental bounded route forecasts and verifier prefix work. Requires ordinary Qwen acceleration and a compatible verified core; exact target routing is preserved. Speed depends on the workload.',
 'agent_qwen4_mtp_depth': 'Maximum tokens proposed together before Qwen4 verifies them. Shared by Strata and llama.cpp.',
 'agent_llama_batch': 'Qwen4 on llama.cpp groups this many prompt tokens in one logical batch.',
 'agent_llama_ubatch': 'Tokens processed together on the device. Smaller values use less working memory. Keep at or below the logical batch.',
 'agent_llama_reserve_mib': 'Minimum free GPU memory requested during automatic fitting. Use 0 for automatic or 1,024–16,384 MiB to increase the reserve.',
 'agent_llama_moe_cache_mib': 'GPU memory for frequently used CPU experts. Set 0 to disable this Windows CUDA cache.',
 'agent_llama_moe_cpu_share': 'Fraction of expert cache misses computed on CPU. Use 0.25 for one quarter. Only applies with the Windows CUDA cache enabled.',
 'agent_llama_n_cpu_moe': 'Number of initial layers whose experts stay on CPU with Windows CUDA. Use 0 for automatic placement. Manual placement disables automatic fitting and the reserve.',
 'agent_reasoning_effort': 'Reasoning level for Qwen4 or for Dory with automatic loop depth.',
 'agent_fcm_effort_mode': 'Independent controller effort. User setting only keeps the selected level. Auto starts Off and accepts explicit scoped requests only up to the controller ceiling.',
 'agent_fcm_reasoning_effort': 'Controller reasoning level, or ceiling in Auto. Off never permits thinking. Only capabilities supported by the selected controller apply; main reasoner settings stay unchanged.',
 'agent_fcm_max_workers': 'Independent controller tasks sharing one resident model. Each task retains its configured context. More concurrent tasks use more cache memory.',
 'dory_loops': 'Dory repeats shared layers for each token. Recommended uses fixed 1; existing saved depths are preserved. Any fixed depth stays unchanged when thinking is switched on or off. Auto uses 1 when reasoning is off, 2 for low or medium and 4 for high or xhigh. Changing depth discards incompatible cached history and can reload the worker.',
 'agent_dory_self_draft': 'Legacy Q8 LoopDraft: propose tokens at one loop, then verify them together at the selected target depth. The target sampler decides the output. Uses extra VRAM; one-loop targets skip neural drafting.',
 'agent_dory_q4_lanes': 'Experimental: parallel continuations share the selected Q4 weights, or Q4 weights derived locally from the selected Q8 model. The selected-depth Q4 target validates output. No speedup or Q8 quality guarantee.',
 'agent_dory_plain_q4': 'Experimental: locally derived Q4 weights for normal decoding or Lookup Drafting. Leave Lookup Drafting off for the plain Q4 baseline. Context and loop depth stay unchanged. Changes precision; Q8 quality is not guaranteed.',
 'agent_dory_lane_count': 'Ceiling for alternative lanes sharing weights and accepted history. Uses fewer lanes or direct decoding when speculation costs too much.',
 'agent_dory_lookahead': 'Ceiling per lane, up to 128. Wider requests fit available GPU memory; startup shows the loaded ceiling. Actual lengths adapt to useful output and decoding cost. Target loops, sampling and context stay unchanged.',
 'agent_dory_lookup_draft': 'Experimental: find repeated token sequences and verify their continuations at the selected target loop depth, including one loop. Works with Q8, Q4 weights or as one Shared Q4 candidate lane. The target sampler decides the output. No neural drafter is used.',
 'agent_dory_draft_tokens': 'Experimental: maximum proposed tokens in a verification batch. Three means three token proposals, not three loops. LoopDraft uses one-loop guesses; Lookup Drafting uses repeated token sequences. Verification uses the selected target depth. Longer batches can cost more when proposals miss.',
 'agent_dory_adaptive_draft': 'Experimental: adjust draft length from accepted prefixes, starting at 3. The target loop depth and sampling stay unchanged. Off restores fixed Draft tokens.',
 'agent_dory_parallel_draft': 'Experimental LoopDraft: probe small windows, reuse useful candidates, grow with consumption, and fall back to fixed drafting after poor probes. Target verification stays unchanged.',
 'agent_dory_parallel_window': 'Window ceiling, not a target size. Starts at 4; only useful windows grow. Verification uses bounded chunks without reducing context.',
 'agent_dory_draft_window_max': 'Experimental: upper bound for Adaptive Draft Window. A larger ceiling reserves more GPU memory, not more context. Fixed Draft tokens is unused while adaptation is enabled.',
 'agent_model_engines': 'Per-model runtime choices for models other than Qwen4. Keys are cached model IDs; only registered combinations are accepted.',
 'agent_gpu_layers': 'Native steering profile placement count, including output/control layers. This hardware-specific value does not control cached llama.cpp auto-fit and is not portable.',
}
_LLAMA_TITLES = {'agent_llama_batch': 'Batch · tokens', 'agent_llama_ubatch': 'Microbatch · tokens',
                 'agent_llama_reserve_mib': 'GPU reserve · MiB', 'agent_llama_moe_cache_mib': 'MoE cache · MiB',
                 'agent_llama_moe_cpu_share': 'CPU share of cache misses', 'agent_llama_n_cpu_moe': 'Expert layers on CPU'}
ENUMS = {'agent_improvement_mode': ['off', 'propose', 'automatic'], 'agent_qwen4_engine': ['strata', 'llama_cpp_qwen4', 'rustingstrata'],
         'agent_llama_batch': list(LLAMA_BATCH_CHOICES), 'agent_llama_ubatch': list(LLAMA_BATCH_CHOICES),
         'agent_strata_prefill': list(STRATA_PREFILL_CHOICES), 'agent_qwen4_mtp_depth': list(QWEN4_MTP_DEPTH_CHOICES),
         'dory_loops': list(DORY_LOOP_CHOICES), 'agent_dory_draft_tokens': list(DORY_DRAFT_TOKEN_CHOICES),
         'agent_dory_draft_window_max': list(DORY_DRAFT_WINDOW_CHOICES),
         'agent_dory_parallel_window': list(DORY_PARALLEL_WINDOW_CHOICES),
         'agent_reasoning_effort': ['low', 'high', 'xhigh'],
         'agent_routine_reasoning_effort': ['low', 'high', 'xhigh', 'off', 'inherit'],
         'agent_fcm_effort_mode': ['user', 'auto'],
         'agent_fcm_reasoning_effort': ['off', 'on', 'low', 'high', 'xhigh'],
         'visual_trial_workflow': ['compact', 'standard']}
BOUNDS = {'agent_context': (1024, 262144), 'agent_reasoning_budget': (0, 131072),
          'agent_route_reasoning_budget': (64, 131072), 'agent_lookup_reasoning_budget': (64, 131072),
          'agent_max_tokens': (0, 65536), 'agent_temperature': (0, 2), 'agent_top_p': (.01, 1),
          'agent_min_p': (0, 1), 'agent_top_k': (0, 100), 'agent_native_threads': (1, 256),
          'agent_native_batch_threads': (1, 256), 'memory_buffer_pool_mib': (64, 65536),
          'memory_ram_checkpoint_seconds': (5, 86400), 'reflection_idle_seconds': (0, 3600),
          'reflection_interval_seconds': (0, 3600), 'reflection_max_cycles_per_hour': (0, 12),
          'reflection_max_images_per_hour': (0, 4), 'agent_gpu_layers': (0, 34)}
BOUNDS['workspace_read_chars'] = (1, 2147483647)
BOUNDS['working_memory_details'] = (1, WORKING_MEMORY_MAX)
BOUNDS['working_memory_conclusions'] = (0, WORKING_MEMORY_MAX)
RESTART_SETTINGS = {'memory_ram_enabled', 'memory_buffer_pool_mib', 'memory_ram_checkpoint_seconds'}
BOUNDS['agent_strata_helper_cache_mib'] = (256, 131072)
BOUNDS['agent_dory_lane_count'] = (2, 4)
BOUNDS['agent_dory_lookahead'] = (1, 128)
BOUNDS.update(dict.fromkeys(_VISION_TOKEN_FIELDS, STRATA_VISION_TOKEN_BOUNDS))
BOUNDS.update(agent_llama_reserve_mib=(0, 16384), agent_llama_moe_cache_mib=(0, 65536),
              agent_llama_moe_cpu_share=(0, 1), agent_llama_n_cpu_moe=(0, 40))
BOUNDS.update(FCM_BOUNDS)
WORKER_SETTINGS = {'agent_strata_prompt_cache', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib',
                   'agent_strata_prefill', 'agent_qwen4_mtp_depth', 'dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead',
                   'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window', *LLAMA_QWEN4_DEFAULTS,
                   *_VISION_TOKEN_FIELDS,
                   'agent_qwen4_engine', 'agent_context', 'agent_native_threads', 'agent_native_batch_threads',
                   'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_strata_qwen4_coordinated', 'agent_model_engines', 'agent_gpu_layers', *FCM_DEFAULTS}
FLOAT_SETTINGS = {'agent_temperature', 'agent_top_p', 'agent_min_p', 'agent_llama_moe_cpu_share'}
TEXT_SETTINGS = {'agent_improvement_mode', 'system_prompt_override', 'conversation_tool_instruction', 'memory_instruction',
                 'reflection_instruction', 'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_qwen4_engine', 'agent_reasoning_effort', 'agent_routine_reasoning_effort', 'visual_trial_workflow', 'agent_fcm_model', 'agent_fcm_device', 'agent_fcm_effort_mode', 'agent_fcm_reasoning_effort'}


def setting_application(key):
    if key == 'visual_trial_workflow':
        return 'Next visual trial batch only; existing batches keep their saved workflow, even when resumed.'
    if key in RESTART_SETTINGS:
        return 'Full app restart required; the open knowledge graph stays unchanged until then.'
    if key in WORKER_SETTINGS:
        return 'Next worker load; active generations and the current trial batch keep their settings.'
    if key.startswith('reflection_') or key == 'autonomous_decisions':
        return 'Next self-assessment after current work finishes; no task is cancelled.'
    return 'Next turn; an active trial keeps its snapshot until the next trial batch.'


def _field_schema(key, *, gpu_ids=()):
    kind = 'string' if key in TEXT_SETTINGS else 'number' if key in FLOAT_SETTINGS else 'integer' if key in BOUNDS else 'boolean'
    rule = {'type': kind, 'description': DESCRIPTIONS.get(key, key.replace('_', ' ').capitalize() + '. Uses the same setting as the main controls.')
            + ' Applies: ' + setting_application(key)}
    if key in BOUNDS:
        rule.update(minimum=BOUNDS[key][0], maximum=BOUNDS[key][1])
    if key in ENUMS:
        rule['enum'] = ENUMS[key][:]
    if key == 'agent_strata_prefill':
        rule.update(type='integer', title='Strata prefill · tokens')
    if key == 'agent_qwen4_mtp':
        rule.update(default=False, title='llama.cpp · Qwen4 MTP (Experimental)')
    if key == 'agent_strata_qwen4_mtp':
        rule.update(default=False, title='Strata · Qwen4 MTP (Experimental)')
    if key == 'agent_strata_qwen4_dflash2':
        rule.update(default=False, title='Qwen acceleration (experimental)')
    if key == 'agent_strata_qwen4_coordinated':
        rule.update(default=False, title='Coordinated prefetch (experimental)')
    if key == 'agent_qwen4_mtp_depth':
        rule.update(type='integer', title='MTP draft depth')
    if key == 'dory_loops':
        rule.update(type=['integer', 'string'], default=DORY_LOOPS_DEFAULT,
                    title='Dory loops', enum_titles={'auto': 'Auto (1–4)'})
    if key == 'agent_dory_self_draft':
        rule.update(default=False, title='LoopDraft (Experimental)')
    if key == 'agent_dory_lookup_draft':
        rule.update(default=False, title='Lookup Drafting (Experimental)')
    if key == 'agent_dory_q4_lanes':
        rule.update(default=False, title='Shared Q4 lanes (Experimental)')
    if key == 'agent_dory_plain_q4':
        rule.update(default=False, title='Q4 weights (Experimental)')
    if key == 'agent_dory_lane_count':
        rule.update(default=DORY_LANES_DEFAULT, title='Max lanes')
    if key == 'agent_dory_lookahead':
        rule.update(default=DORY_LOOKAHEAD_DEFAULT, title='Max lookahead tokens')
    if key == 'agent_dory_draft_tokens':
        rule.update(type='integer', default=DORY_DRAFT_TOKENS_DEFAULT, title='Draft tokens (Experimental)')
    if key == 'agent_dory_adaptive_draft':
        rule.update(default=False, title='Adaptive Draft Window (Experimental)')
    if key == 'agent_dory_parallel_draft':
        rule.update(default=False, title='Parallel drafting (Experimental)')
    if key == 'agent_dory_parallel_window':
        rule.update(type='integer', default=DORY_PARALLEL_WINDOW_DEFAULT, title='Window ceiling (Experimental)')
    if key == 'agent_dory_draft_window_max':
        rule.update(type='integer', default=DORY_DRAFT_WINDOW_MAX_DEFAULT, title='Max draft tokens (Experimental)')
    if key in _LLAMA_TITLES:
        rule.update(type='number' if key in FLOAT_SETTINGS else 'integer', title='llama.cpp · ' + _LLAMA_TITLES[key])
    if key == 'visual_trial_workflow':
        from .visual_workflow import WORKFLOW_LABELS
        rule.update(title='Trial workflow', enum_titles=dict(WORKFLOW_LABELS))
    if key in FCM_DEFAULTS:
        rule.update(default=FCM_DEFAULTS[key], title={
            'agent_fcm_enabled': 'Enable fast controller · hybrid',
            'agent_fcm_device': 'Controller device',
            'agent_fcm_effort_mode': 'Controller effort mode', 'agent_fcm_reasoning_effort': 'Controller reasoning level / ceiling',
            'agent_fcm_model': 'Fast controller model', 'agent_fcm_context': 'Controller context · tokens',
            'agent_fcm_max_tokens': 'Controller output · tokens', 'agent_fcm_threads': 'Controller CPU threads',
            'agent_fcm_max_workers': 'Max concurrent tasks'}[key])
    if key == 'agent_fcm_effort_mode':
        rule['enum_titles'] = {'user': 'User setting only', 'auto': 'Auto'}
    if key == 'agent_fcm_reasoning_effort':
        rule['enum_titles'] = {'off': 'Off', 'on': 'On', 'low': 'Low', 'high': 'High', 'xhigh': 'XHigh'}
    if key in _VISION_TOKEN_FIELDS:
        rule['title'] = 'Strata image tokens · ' + ('minimum' if key == _VISION_TOKEN_FIELDS[0] else 'maximum')
    if key in WORKING_MEMORY_DEFAULTS:
        rule['title'] = 'Detailed beliefs' if key == 'working_memory_details' else 'Compact conclusions'
    if key == 'agent_model_engines':
        rule.update(type='object', additionalProperties={'type': 'string', 'enum': ['auto', 'ollama', 'strata', 'strata_dory', 'llama_cpp_qwen4', 'rustingstrata']})
    if key == 'character_limits':
        from .limits_policy import overrides_schema
        rule.update(overrides_schema())
    if key in {'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_fcm_device'}:
        rule['enum'] = list(dict.fromkeys(['auto', 'cpu', *gpu_ids]))
    return rule


def validate_profile_fields(settings, changes, *, allow_legacy=False):
    """Validate individual fields before paired settings are merged into an import."""
    from jsonschema import Draft202012Validator
    declared = {key for group in GROUPS for key in group[3]}
    for key, value in changes.items():
        if key in LEGACY_QWEN_LANE_SETTINGS:
            if not allow_legacy:
                raise ValueError('Retired Qwen lane control; use Qwen acceleration: ' + key)
            {'strata_shared_lanes': validate_strata_shared_lanes,
             'strata_lane_version': validate_strata_lane_version,
             'strata_lane_budget': validate_strata_lane_budget}[key](value)
            continue  # Read older packages without making these fields editable again.
        if key not in declared or key not in settings:
            raise ValueError('Undeclared Harness setting: ' + key)
        if key in WORKING_MEMORY_DEFAULTS:
            validate_working_memory(key, value)
        if key == 'agent_strata_prefill':
            validate_strata_prefill(value)
        if key == 'agent_qwen4_mtp_depth':
            validate_qwen4_mtp_depth(value)
        if key == 'dory_loops':
            validate_dory_loops(value)
        if key == 'agent_dory_draft_tokens':
            validate_dory_draft_tokens(value)
        if key == 'agent_dory_draft_window_max':
            validate_dory_draft_window_max(value)
        if key == 'agent_dory_parallel_window':
            validate_dory_parallel_window(value)
        if key in LLAMA_QWEN4_DEFAULTS:
            validate_llama_setting(key, value)
        if key in FCM_DEFAULTS:
            validate_fcm_setting(key, value)
        rule = _field_schema(key)
        if key in {'reasoning_gpu_device', 'agent_strata_vision_gpu_device', 'agent_strata_helper_gpu_device', 'agent_fcm_device'}:
            # UUID remains stable if enumeration order changes. Runtime owns availability.
            rule.pop('enum', None)
            rule['pattern'] = r'^(auto|cpu|GPU-[A-Za-z0-9-]+)$'
        errors = list(Draft202012Validator(rule).iter_errors(value))
        if errors:
            raise ValueError(f'{key}: {errors[0].message}')
        if key == 'agent_model_engines':
            from .model_runtimes import runtime_choices
            for model, engine in value.items():
                if engine not in {choice[0] for choice in runtime_choices(model)}:
                    raise ValueError(f'{model}: runtime {engine!r} is not supported by its installed adapter.')


def validate_profile_changes(settings, changes):
    """Validate the selected settings together before applying edits."""
    validate_profile_fields(settings, changes)
    if {'agent_model', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_adaptive_draft', 'agent_dory_parallel_draft'} & changes.keys():
        merged = settings | changes
        validate_dory_draft_modes(merged.get('agent_dory_adaptive_draft', False),
                                  merged.get('agent_dory_parallel_draft', False),
                                  lookup=merged.get('agent_dory_lookup_draft', False),
                                  q4_lanes=merged.get('agent_dory_q4_lanes', False),
                                  plain_q4=merged.get('agent_dory_plain_q4', False) or (is_dory_q4_model(merged.get('agent_model')) and not merged.get('agent_dory_q4_lanes')),
                                  self_draft=merged.get('agent_dory_self_draft', False))
    if LLAMA_QWEN4_DEFAULTS.keys() & changes.keys():
        validate_llama_qwen4(dict(settings, **changes))
    if FCM_DEFAULTS.keys() & changes.keys():
        validate_fcm_settings(dict(settings, **changes))
    if any(key in changes for key in _VISION_TOKEN_FIELDS):
        validate_strata_vision_tokens(*(changes.get(key, settings.get(key, STRATA_VISION_TOKEN_DEFAULT))
                                       for key in _VISION_TOKEN_FIELDS))
    result = deepcopy(changes)
    if 'agent_strata_vision_gpu_device' in changes and settings.get('agent_model'):
        result['agent_strata_vision_devices'] = dict(settings.get('agent_strata_vision_devices') or {},
            **{settings['agent_model']: changes['agent_strata_vision_gpu_device']})
    return result


def _import_context_evidence(settings):
    """Inspect only the selected cached file/profile; never start a service."""
    from pathlib import Path
    from .model_context import gguf_context_info
    provider, model = settings.get('agent_provider', ''), settings.get('agent_model', '')
    path = None
    if provider == 'llama_cached':
        from .cache import ModelCache, SPECS
        if model in SPECS:
            spec = SPECS[model]
            name = next((name for name in spec.required if name.lower().endswith('.gguf') and 'mmproj' not in name.lower()), None)
            if name:
                path = ModelCache().resolve(model) / name
        elif isinstance(model, str) and model.startswith('local-gguf-'):
            from .local_model_registry import custom_model
            row = custom_model(model)
            path = Path(row['path']) if row else None
        else:
            from .cached_llama import SHARED_MODELS
            path = SHARED_MODELS.get(model, (None,))[0]
    elif provider == 'gemma_local':
        from .gemma_runtime import PROFILE_ID, profile_spec
        profile = profile_spec(model or PROFILE_ID)
        name = next(name for name in profile['files'] if 'mmproj' not in name)
        path = profile['directory'] / name
        if not path.is_file():
            return {'source': 'pinned_gemma_profile', 'native_context_length': profile['context'],
                    'local_file_present': False, 'runtime_fit_verified': False, 'weights_loaded': False}
    elif provider == 'native_steering':
        import json
        from .agent_runtime import MODEL_VARIANTS
        base = MODEL_VARIANTS.get(settings.get('agent_model_variant', 'bf16'))
        if base:
            profile = base / 'profile.json'
            if profile.is_file() and profile.stat().st_size <= 1024 * 1024:
                value = json.loads(profile.read_text(encoding='utf-8'))
                filename = value.get('model', {}).get('path')
                if filename:
                    path = Path(filename)
                    if not path.is_absolute(): path = base / path
    if path is None or not Path(path).is_file():
        return {'source': 'unavailable_local_metadata', 'native_context_length': None,
                'runtime_fit_verified': False, 'weights_loaded': False}
    evidence = gguf_context_info(path)
    # Portable preview reports must not carry the owner's local filesystem path.
    evidence['filename'] = Path(evidence.pop('path')).name
    return evidence


def validate_import_context(settings, changes):
    """Return compatibility evidence/errors; never clamp, load or write settings.

    Native training limits and host input bounds do not prove hardware fit.
    Unknown service/runtime limits are explicitly reported as unknown.
    """
    from .cache import QWEN4_MODEL_IDS
    from .conversation import MAX_CONTEXT, conversation_budget
    from .model_runtimes import runtime_engine_for
    merged = dict(settings, **changes)
    provider, model = merged.get('agent_provider', ''), merged.get('agent_model', '')
    report = {'valid': True, 'errors': [], 'warnings': [], 'model_id': model, 'provider': provider,
              'engine': provider, 'requested_context': merged.get('agent_context'),
              'requested_reasoning_budget': merged.get('agent_reasoning_budget'),
              'native_context': None, 'runtime_context_limit': None, 'host_context_limit': MAX_CONTEXT,
              'hardware_fit_verified': False, 'evidence': {}}
    errors, warnings = report['errors'], report['warnings']
    try:
        validate_profile_changes(settings, changes)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    context, reasoning = report['requested_context'], report['requested_reasoning_budget']
    if type(context) is not int or not 1024 <= context <= MAX_CONTEXT:
        errors.append(f'Context must be an integer from 1024 to {MAX_CONTEXT}; no value was changed.')
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= 131072):
        errors.append('Reasoning budget must be an integer from 0 to 131072.')
    try:
        conversation_budget(merged)
    except (ValueError, RuntimeError) as exc:
        errors.append(str(exc))
    if provider == 'llama_cached':
        try:
            report['engine'] = runtime_engine_for(merged)
        except ValueError as exc:
            errors.append(str(exc))
    elif provider == 'gemma_local':
        from .gemma_runtime import MODEL_CONTEXT
        report['runtime_context_limit'] = MODEL_CONTEXT
        if changes.get('enable_thinking'):
            errors.append('The selected Gemma profile does not enable thinking; leave it off or choose another profile.')
    elif provider == 'qwen3_omni':
        report['runtime_context_limit'] = 65536
    if changes.get('agent_qwen4_mtp') and (model not in QWEN4_MODEL_IDS or report['engine'] != 'llama_cpp_qwen4'):
        errors.append('The imported llama.cpp MTP setting requires Qwen4 on native llama.cpp.')
    parallel_supported = (sys.platform == 'win32' and provider == 'llama_cached'
                          and model == QWEN4_IQ4_XS_ID and report['engine'] == 'strata')
    parallel = parallel_supported and merged.get('agent_strata_qwen4_dflash2') is True
    if changes.get('agent_strata_qwen4_dflash2') and not parallel_supported:
        errors.append('The imported DFlash2 setting requires Qwen4 IQ4_XS on Strata for Windows.')
    if parallel:
        if merged.get('reasoning_gpu_device') == 'cpu':
            errors.append('Qwen acceleration requires an NVIDIA reasoning GPU.')
        warnings.append('Qwen acceleration uses local DFlash2 and the latest verified core. '
                        'Saved MTP and expert helper preferences stay inactive while it is enabled.')
    if merged.get('agent_strata_qwen4_coordinated') is True:
        warnings.append('Coordinated prefetch is experimental and activates only with ordinary DFlash2 on a compatible verified sm86 worker. '
                        'Unsupported configurations keep ordinary behavior; speed is workload-dependent.'
                        if parallel else 'Coordinated prefetch stays inactive until compatible Qwen acceleration is enabled.')
    if changes.get('agent_strata_qwen4_mtp'):
        if model not in QWEN4_MODEL_IDS or report['engine'] != 'strata':
            errors.append('The imported Strata MTP setting requires Qwen4 on Strata.')
        elif not parallel:
            warnings.append('Strata MTP requires a local Qwen4 draft pack. Prepare it with python scripts/prepare_strata_mtp.py.')
    dory = provider == 'llama_cached' and is_dory_model(model)
    if changes.get('agent_strata_prompt_cache') and report['engine'] not in ('strata', 'strata_dory'):
        warnings.append('Strata prompt reuse is dormant for the selected runtime; it will not change this model’s cache behavior.')
    if report['engine'] == 'strata_dory' and merged.get('reasoning_gpu_device') == 'cpu':
        errors.append('Dory CUDA requires an NVIDIA GPU. Choose a reasoning GPU or a different runtime.')
    try:
        validate_dory_draft_modes(merged.get('agent_dory_adaptive_draft', False),
                                  merged.get('agent_dory_parallel_draft', False),
                                  lookup=merged.get('agent_dory_lookup_draft', False),
                                  q4_lanes=merged.get('agent_dory_q4_lanes', False),
                                  plain_q4=merged.get('agent_dory_plain_q4', False) or (is_dory_q4_model(merged.get('agent_model')) and not merged.get('agent_dory_q4_lanes')),
                                  self_draft=merged.get('agent_dory_self_draft', False))
    except ValueError as exc:
        if str(exc) not in errors:
            errors.append(str(exc))
    draft_changes = {'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window'} & changes.keys()
    if (changes.get('agent_dory_self_draft') or changes.get('agent_dory_lookup_draft') or changes.get('agent_dory_plain_q4') or changes.get('agent_dory_q4_lanes') or draft_changes) and report['engine'] != 'strata_dory':
        warnings.append('Dory acceleration stays dormant until you select Strata · Dory CUDA.')
    elif draft_changes and not (merged.get('agent_dory_lookup_draft')
            or merged.get('agent_dory_self_draft') and merged.get('dory_loops') != 1):
        warnings.append('Draft tokens apply when Lookup Drafting is enabled at any depth, or LoopDraft is enabled above one loop.')
    if {'agent_dory_lane_count', 'agent_dory_lookahead'} & changes.keys() and not merged.get('agent_dory_q4_lanes'):
        warnings.append('Lanes and lookahead apply when Shared Q4 lanes is enabled.')
    if 'dory_loops' in changes and not dory:
        warnings.append('Dory loops is dormant. Select Dory to use this depth. Imported sampling and context settings apply to the active model.')
    if 'agent_reasoning_effort' in changes and model not in QWEN4_MODEL_IDS:
        if dory and merged.get('dory_loops') != 'auto':
            warnings.append('Dory has a fixed depth. The reasoning level takes effect when Dory loops is set to Auto.')
        elif not dory:
            warnings.append('The selected model does not use reasoning levels. This preference remains dormant.')
    try:
        report['evidence'] = _import_context_evidence(merged)
        report['native_context'] = report['evidence'].get('native_context_length')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        warnings.append('Local context metadata could not be verified: ' + str(exc))
    native, runtime = report['native_context'], report['runtime_context_limit']
    if type(context) is int:
        for label, limit in [('cached model’s advertised native', native), ('installed runtime profile’s', runtime)]:
            if type(limit) is int and context > limit:
                errors.append(f'Requested context {context} exceeds the {label} context limit of {limit}; choose a compatible value explicitly.')
        if type(reasoning) is int and reasoning >= context:
            warnings.append('The requested reasoning budget fills or exceeds the context. Actual requests must reserve room for input and final output; the runtime may use fewer thinking tokens.')
    if native is None:
        warnings.append('The selected model’s native context limit is unknown from local metadata; no service was contacted to guess it.')
    if runtime is None:
        warnings.append('No separate runtime context ceiling is declared here. Allocation and actual prompt fit still require runtime validation.')
    warnings.append('Model metadata does not guarantee enough RAM/VRAM or inference quality at this context. No model was loaded and no setting was changed.')
    report['valid'] = not errors
    return report


def inactive_qwen4_drafting_settings(settings):
    """Keep dormant runtime preferences local when editing or sharing a profile."""
    from .cache import QWEN4_MODEL_IDS
    from .model_runtimes import runtime_engine_for
    switches = {'strata': 'agent_strata_qwen4_mtp', 'llama_cpp_qwen4': 'agent_qwen4_mtp'}
    inactive = {*switches.values(), 'agent_strata_qwen4_dflash2', 'agent_strata_qwen4_coordinated', *LEGACY_QWEN_LANE_SETTINGS}
    if settings.get('agent_provider') == 'llama_cached' and settings.get('agent_model') in QWEN4_MODEL_IDS:
        try:
            engine = runtime_engine_for(settings)
            if sys.platform == 'win32' and settings['agent_model'] == QWEN4_IQ4_XS_ID and engine == 'strata':
                inactive.discard('agent_strata_qwen4_dflash2')
                if settings.get('agent_strata_qwen4_dflash2') is True:
                    inactive.discard('agent_strata_qwen4_coordinated')
                    return inactive | {'agent_qwen4_mtp_depth', 'agent_strata_helper_gpu_device', 'agent_strata_helper_cache_mib'}
            inactive.discard(switches.get(engine))
        except ValueError:
            pass  # An unavailable runtime has no active MTP switch.
    return inactive


def harness_profile(settings):
    from .gpu_devices import gpu_inventory
    gpu_ids = [row['uuid'] for row in gpu_inventory()]
    inactive_drafting = inactive_qwen4_drafting_settings(settings)
    nodes = []
    for index, (ident, title, description, keys) in enumerate(GROUPS):
        values, schemas = {}, {}
        for key in keys:
            if key not in settings or key in inactive_drafting:
                continue
            if key in ('agent_dory_adaptive_draft', 'agent_dory_draft_window_max'):
                continue  # Preserve legacy imports without presenting two experimental modes.
            if key in ('dory_loops', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window') and (settings.get('agent_provider') != 'llama_cached'
                                       or not is_dory_model(settings.get('agent_model'))):
                continue
            if key in ('agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window') and (settings.get('agent_model_engines') or {}).get(settings.get('agent_model')) != 'strata_dory':
                continue
            value = settings.get(key, '')
            if key == 'agent_strata_vision_gpu_device':
                value = (settings.get('agent_strata_vision_devices') or {}).get(settings.get('agent_model'), value)
            values[key] = value
            schemas[key] = _field_schema(key, gpu_ids=gpu_ids)
            if key == 'agent_dory_draft_tokens' and settings.get('agent_dory_lookup_draft'):
                schemas[key].update(title='Lookup batch (Experimental)', description=
                    'Experimental: maximum repeated-sequence proposals verified together at the selected target loop depth, including one loop. '
                    'Three means three proposals, not three loops. Applies on the next worker load.')
            elif key == 'agent_dory_draft_tokens' and settings.get('agent_dory_parallel_draft'):
                schemas[key].update(title='Verify batch (Experimental)', description=
                    'Experimental: guesses verified together at the selected target loop depth. Three verifies three guesses at a time even with a 64-position proposal window. '
                    'Applies on the next worker load.')
        position = list(VISUAL_POSITIONS.get(ident, [(index % 3) * 310, (index // 3) * 230]))
        nodes.append({'id': ident, 'kind': 'stage', 'title': title, 'description': description,
                      'attributes': values, 'attribute_schema': schemas,
                      'template_filter': STAGE_TEMPLATES.get(ident, ident), 'position': position})
    edges = [{'source': a, 'target': b, 'port': 'next'} for a, b in
             [('conversation', 'user_updates'), ('user_updates', 'memory'), ('memory', 'reasoning'), ('reasoning', 'tools'),
              ('reasoning', 'user_updates'), ('tools', 'user_updates'),
              ('runtime', 'reasoning'), ('tools', 'assessment'), ('assessment', 'memory'),
              ('fast_controller', 'reasoning'), ('fast_controller', 'visual'),
              ('limits', 'tools'),
              ('assessment', 'read_continuation'), ('read_continuation', 'tools'), ('read_continuation', 'memory'),
              ('runtime', 'visual'), ('visual_frame', 'visual_evidence'), ('visual_evidence', 'visual_compare'),
              ('visual_compare', 'visual_reconsider'), ('visual_reconsider', 'visual'),
              ('visual', 'visual_predict'), ('visual_predict', 'visual_validation'), ('visual_validation', 'visual_actions'),
              ('visual_actions', 'visual_frame'), ('tools', 'web_gate'), ('web_gate', 'web_observe'),
              ('web_observe', 'web_act'), ('web_act', 'web_observe')]]
    # State reconciliation and focused reviews share the current decision;
    # these edges do not schedule additional inference stages.
    conditions = {
        ('fast_controller', 'reasoning'): 'Bounded assignments return to the main reasoner for review; all normal validation still applies.',
        ('fast_controller', 'visual'): 'The reasoner and optional text controller share current observation evidence. A vision observer supplies text when a controller needs it.',
        ('assessment', 'read_continuation'): 'Only an unchanged assessed goal with an eligible successful pinned read.',
        ('read_continuation', 'tools'): 'The model chose the next saved page; rebind the receipt and validate normally.',
        ('read_continuation', 'memory'): 'The model declined paging or needs deeper planning; no action has run.',
        ('reasoning', 'user_updates'): 'Only when an update arrives during inference; reconsider the unexecuted call.',
        ('tools', 'user_updates'): 'An executing tool finishes first; retain its receipt for the next decision.',
        ('reasoning', 'tools'): 'No queued update requires reconsideration; normal schema and permission checks still apply.',
        ('limits', 'tools'): 'Shared request snapshot supplies optional text caps; this is configuration, not an inference stage.',
        ('visual_evidence', 'visual_compare'): 'Latest results and saved understanding enter the same decision; predictions, repetition or conflicts add focused comparison.',
        ('visual_compare', 'visual_reconsider'): 'Reconcile evidence with saved understanding; revise findings when useful.',
        ('visual_reconsider', 'visual'): 'Continue the same decision to choose operations; no additional inference stage.',
        ('visual', 'visual_predict'): 'The same decision can optionally predict whether the final image should change.',
        ('visual_predict', 'visual_validation'): 'Prediction accompanies the action response; it does not add a model call.',
    }
    for edge in edges:
        condition = conditions.get((edge['source'], edge['target']))
        if condition:
            edge['condition'] = condition
    edges.extend([
        {'source': 'visual_evidence', 'target': 'visual', 'port': 'next'},
        {'source': 'visual', 'target': 'visual_validation', 'port': 'next'},
        {'source': 'visual_validation', 'target': 'visual_evidence', 'port': 'next',
         'condition': 'An accepted preview or explicit recall can return evidence without moving the environment. Recall paired with actions waits for the execution checkpoint.'},
        {'source': 'visual_validation', 'target': 'visual', 'port': 'next',
         'condition': 'Only if local validation/format repair cannot resolve the response; report the error without executing actions.'},
    ])
    return {'id': 'core-harness', 'title': 'Agent Harness', 'description':
            'Projects and visual trials share a decision loop. Each uses its own evidence. Core connections are read-only. '
            'Create a sandbox workflow to author executable connections. Trial runs keep their original settings. '
            'Field tooltips explain when edits apply; memory RAM and persistence changes require an app restart.',
            'mode': 'profile', 'graph': {'nodes': nodes, 'edges': edges, 'start': 'conversation'}}


def profile_updates(original, edited):
    """Compare declared fields only; graph text cannot introduce settings keys."""
    from jsonschema import Draft202012Validator
    originals = {n['id']: n for n in original['graph']['nodes']}
    nodes = edited.get('graph', {}).get('nodes', [])
    if len(nodes) != len(originals) or {n.get('id') for n in nodes} != set(originals):
        raise ValueError('Profile stages cannot be added, removed or duplicated.')
    if edited['graph'].get('edges') != original['graph'].get('edges') or edited['graph'].get('start') != original['graph'].get('start'):
        raise ValueError('Core connections describe application code and cannot be rewired here.')
    changes = {}
    for node in edited['graph']['nodes']:
        old = originals.get(node.get('id'))
        if old is None or set(node.get('attributes', {})) != set(old['attributes']):
            raise ValueError('Profile nodes and attribute names cannot be changed.')
        for key, value in node['attributes'].items():
            if type(value) is type(old['attributes'][key]) and value == old['attributes'][key]:
                continue
            errors = list(Draft202012Validator(old['attribute_schema'][key]).iter_errors(value))
            if errors:
                raise ValueError(f'{key}: {errors[0].message}')
            if key in changes and changes[key] != value:
                raise ValueError(f'{key} has conflicting edits in two stages.')
            changes[key] = deepcopy(value)
    baseline = {key: value for node in originals.values() for key, value in node['attributes'].items()}
    result = validate_profile_changes(baseline, changes)
    if 'agent_dory_parallel_draft' in result:
        result['agent_dory_adaptive_draft'] = False
    return result
