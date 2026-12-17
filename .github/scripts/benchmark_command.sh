#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Handle a /benchmark PR comment: verify the commenter holds Maintain/Admin, read
# its flags, then dispatch adapter-benchmark.yaml (from the default branch)
# against the PR's head commit. On rejection, react and reply naming the
# requirement.
#
#   /benchmark                          the first model of the benchmark
#   /benchmark --model granite-4.2-3b   another model
#   /benchmark --no-cache               re-run a commit that already has its row
#   /benchmark --only answerability     some cells (intrinsic or intrinsic/technology)
#   /benchmark --limit 20               a smoke: 20 rows per set, never recorded
#   /benchmark --leg vllm26             one vLLM line of the commit
#   /benchmark --vllm-mode piecewise    one vLLM mode's row of each line (default:
#                                       every mode of the line's group)
#   /benchmark --models /vol/x/mix,org/gs@<sha> --adapters /vol/lib
#                                       other composed models than the runner's
#                                       settings', and the libraries they came from
#                                       (each a folder on the volume, or owner/name
#                                       at a full revision)
#   /benchmark --models ... --model-adapters a=answerability,b=guardian_core/sr
#                                       their adapters whose names say no cell
#                                       (--adapters and --model-adapters only
#                                       with --models: the runner's models come
#                                       with its own)
#
# Same conventions as gpu_test_command.sh, and for the same reasons:
#   - It runs on a GitHub-hosted runner, so it is checked in rather than baked into
#     the runner image. It is fast-fail UX only: the authoritative role gate is
#     /opt/gsw/check_role.sh, the first step of adapter-benchmark.yaml.
#   - GitHub-controlled values arrive as quoted positional args, never interpolated
#     into this script, so a crafted login or comment cannot inject shell.
#   - Only the comment's FIRST line is the command; an unknown flag is declined
#     rather than ignored (`--nocache` must not quietly return a cached result).
#
# The model id is checked for shape only. The list of models lives with the
# benchmark (its adapters.yaml, on the GPU runner), and an unknown id fails
# that run with a reply here, rather than this script keeping a second list to
# go stale.
#
# Usage: benchmark_command.sh <actor-login> <pr-number> <comment-id> <comment-body>
# Env:   GH_TOKEN, GITHUB_REPOSITORY, DEFAULT_BRANCH, SCRIPT_DIR
set -euo pipefail

ACTOR="${1:?usage: benchmark_command.sh <actor-login> <pr-number> <comment-id> <comment-body>}"
PR_NUMBER="${2:?missing pr number}"
COMMENT_ID="${3:?missing comment id}"
# May legitimately be empty or multi-line, so no :? guard.
BODY="${4:-}"

REPO="${GITHUB_REPOSITORY:?}"
DEFAULT_BRANCH="${DEFAULT_BRANCH:?}"
SCRIPT_DIR="${SCRIPT_DIR:?}"

USAGE='Usage: `/benchmark [--model <id>] [--no-cache] [--only <cells>] [--limit <rows>] [--leg <vllmNN>] [--vllm-mode <mode>] [--models <folders or owner/name@sha>] [--adapters <same>] [--model-adapters <name=intrinsic,...>]`.'

react() {
  gh api -X POST "repos/${REPO}/issues/comments/${COMMENT_ID}/reactions" \
    -f content="$1" >/dev/null
}

reply() {
  gh api -X POST "repos/${REPO}/issues/${PR_NUMBER}/comments" -f body="$1" >/dev/null
}

if ! ROLE_MSG="$("${SCRIPT_DIR}/check_role.sh" "$ACTOR" 2>&1)"; then
  react '-1'
  reply "@${ACTOR} \`/benchmark\` requires the **Maintain** or **Admin** role. Not launching."
  echo "$ROLE_MSG" >&2
  exit 1
fi

# Exit 0: a mistyped command is user error, not a broken workflow.
decline() {
  react 'confused'
  reply "@${ACTOR} $1"$'\n\n'"${USAGE}"
  echo "declined: $2" >&2
  exit 0
}

# The first line only; \r stripped (GitHub sends CRLF). read -ra rather than an
# unquoted expansion, which would glob-expand an attacker's text.
FIRST_LINE="$(printf '%s' "$BODY" | head -n1 | tr -d '\r')"
read -ra TOKENS <<<"$FIRST_LINE"
CMD="${TOKENS[0]:-}"
# The workflow's startsWith prefilter also lets `/benchmarks` through.
[[ "$CMD" == "/benchmark" ]] || decline "\`${CMD}\` is not the benchmark command." \
  "not a command: '$CMD'"

MODEL=""
NO_CACHE=false
# `--flag value` or `--flag=value`, each value checked for its shape.
ONLY="" LIMIT="" LEG="" VLLM_MODE="" MODELS="" ADAPTERS="" MODEL_ADAPTERS=""
for ((i = 1; i < ${#TOKENS[@]}; i++)); do
  case "${TOKENS[i]}" in
    --no-cache) NO_CACHE=true ;;
    --model)
      i=$((i + 1))
      MODEL="${TOKENS[i]:-}"
      [[ -n "$MODEL" ]] || decline "\`--model\` needs a model id." "--model without a value"
      ;;
    --model=*) MODEL="${TOKENS[i]#--model=}" ;;
    --only|--only=*)
      if [[ "${TOKENS[i]}" == --only ]]; then i=$((i + 1)); ONLY="${TOKENS[i]:-}"; else ONLY="${TOKENS[i]#--only=}"; fi
      [[ "$ONLY" =~ ^[a-z_]+(/[a-z]+)?(,[a-z_]+(/[a-z]+)?)*$ ]] ||
        decline "\`--only\` takes intrinsic or intrinsic/technology ids, comma-separated." "bad --only"
      ;;
    --limit|--limit=*)
      if [[ "${TOKENS[i]}" == --limit ]]; then i=$((i + 1)); LIMIT="${TOKENS[i]:-}"; else LIMIT="${TOKENS[i]#--limit=}"; fi
      [[ "$LIMIT" =~ ^[1-9][0-9]{0,3}$ ]] ||
        decline "\`--limit\` takes a number of rows, 1 to 9999." "bad --limit"
      ;;
    --leg|--leg=*)
      if [[ "${TOKENS[i]}" == --leg ]]; then i=$((i + 1)); LEG="${TOKENS[i]:-}"; else LEG="${TOKENS[i]#--leg=}"; fi
      [[ "$LEG" =~ ^vllm[0-9]+$ ]] || decline "\`--leg\` takes a vLLM line, e.g. vllm26." "bad --leg"
      ;;
    --vllm-mode|--vllm-mode=*)
      if [[ "${TOKENS[i]}" == --vllm-mode ]]; then i=$((i + 1)); VLLM_MODE="${TOKENS[i]:-}"; else VLLM_MODE="${TOKENS[i]#--vllm-mode=}"; fi
      [[ "$VLLM_MODE" =~ ^[a-z][a-z0-9-]{0,31}$ ]] ||
        decline "\`--vllm-mode\` takes a vLLM mode of the benchmark, e.g. piecewise or eager." "bad --vllm-mode"
      ;;
    --models|--models=*|--adapters|--adapters=*)
      # Each a folder on the storage volume (absolute, plain characters, no "..")
      # or a Hub repository at a full revision; the harness checks them too.
      flag="${TOKENS[i]%%=*}"
      if [[ "${TOKENS[i]}" == "$flag" ]]; then i=$((i + 1)); value="${TOKENS[i]:-}"; else value="${TOKENS[i]#*=}"; fi
      value="${value#\"}"; value="${value%\"}"
      IFS=, read -ra refs <<< "$value"
      [[ ${#refs[@]} -gt 0 ]] || decline "\`$flag\` takes folders on the volume or owner/name@<sha>, comma-separated." "empty $flag"
      for ref in "${refs[@]}"; do
        if [[ "$ref" == /* ]]; then
          [[ "$ref" =~ ^/([A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+$ && "/$ref/" != */../* && "/$ref/" != */./* ]] ||
            decline "\`$flag\` takes folders on the volume (absolute, no \`..\`) or owner/name@<sha>." "bad $flag"
        else
          [[ "$ref" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*@[0-9a-f]{40}$ ]] ||
            decline "\`$flag\` takes a Hub repository at a full revision, owner/name@<40-character sha>." "bad $flag"
        fi
      done
      if [[ "$flag" == --models ]]; then MODELS="$value"; else ADAPTERS="$value"; fi
      ;;
    --model-adapters|--model-adapters=*)
      if [[ "${TOKENS[i]}" == --model-adapters ]]; then i=$((i + 1)); MODEL_ADAPTERS="${TOKENS[i]:-}"; else MODEL_ADAPTERS="${TOKENS[i]#--model-adapters=}"; fi
      [[ "$MODEL_ADAPTERS" =~ ^[A-Za-z0-9._-]+=[a-z0-9_]+(/[a-z0-9_]+)?(,[A-Za-z0-9._-]+=[a-z0-9_]+(/[a-z0-9_]+)?)*$ ]] ||
        decline "\`--model-adapters\` takes name=intrinsic[/technology], comma-separated." "bad --model-adapters"
      ;;
    -*) decline "\`${TOKENS[i]}\` is not a benchmark option." "unknown flag: '${TOKENS[i]}'" ;;
    *) : ;;  # prose after the command
  esac
done

if [[ -n "$ADAPTERS$MODEL_ADAPTERS" && -z "$MODELS" ]]; then
  decline "\`--adapters\` and \`--model-adapters\` describe the models given with them: add \`--models\`." \
    "libraries without models"
fi

# The id ends up in an API request and a cluster job name: constrain its shape.
if [[ -n "$MODEL" && ! "$MODEL" =~ ^[a-z0-9][a-z0-9.-]{0,63}$ ]]; then
  decline "\`${MODEL}\` is not a model id." "malformed model id: '$MODEL'"
fi

SHA="$(gh api "repos/${REPO}/pulls/${PR_NUMBER}" --jq '.head.sha')"
ERR="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/gh_dispatch_err"

# The new inputs go only when asked for: a default branch whose workflow predates
# them still takes a plain /benchmark.
EXTRA=()
[[ -n "$ONLY" ]] && EXTRA+=(-f only="$ONLY")
[[ -n "$LIMIT" ]] && EXTRA+=(-f limit="$LIMIT")
[[ -n "$LEG" ]] && EXTRA+=(-f leg="$LEG")
[[ -n "$VLLM_MODE" ]] && EXTRA+=(-f vllm_mode="$VLLM_MODE")
[[ -n "$MODELS" ]] && EXTRA+=(-f models="$MODELS")
[[ -n "$ADAPTERS" ]] && EXTRA+=(-f adapters="$ADAPTERS")
[[ -n "$MODEL_ADAPTERS" ]] && EXTRA+=(-f model_adapters="$MODEL_ADAPTERS")

# The reaction comes AFTER a successful dispatch: a rocket followed by an error
# would read as though something launched and then broke.
if ! gh workflow run adapter-benchmark.yaml \
       --ref "$DEFAULT_BRANCH" \
       -f sha="$SHA" \
       -f pr_number="$PR_NUMBER" \
       -f model="$MODEL" \
       -f no_cache="$NO_CACHE" ${EXTRA[@]+"${EXTRA[@]}"} 2>"$ERR"; then
  echo "dispatch failed:" >&2
  cat "$ERR" >&2
  decline "could not launch the benchmark." "dispatch rejected"
fi

react 'rocket'

# A model by its last part only: a storage path stays off this public log.
NAMES=""
IFS=, read -ra refs <<< "$MODELS"
for ref in ${refs[@]+"${refs[@]}"}; do name="${ref##*/}"; NAMES="${NAMES:+$NAMES }${name%@*}"; done
echo "Dispatched adapter-benchmark.yaml (model=${MODEL:-default}, no_cache=${NO_CACHE}${ONLY:+, only=$ONLY}${LIMIT:+, limit=$LIMIT}${LEG:+, leg=$LEG}${VLLM_MODE:+, vllm_mode=$VLLM_MODE}${NAMES:+, models=$NAMES}) for PR #${PR_NUMBER} at ${SHA} (by ${ACTOR})"
