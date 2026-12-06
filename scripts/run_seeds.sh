#!/usr/bin/env bash
# =============================================================================
# run_seeds.sh — variabilidad entre semillas de la etapa 2, en UNA GPU y en serie, semilla por semilla:
#   1. ajuste NF4 de los 4 modelos          (configs/queues/stage2_seeds_train.txt, scripts/train.py)
#   2. Y-Decoder de VL-JEPA de esa semilla  (configs/queues/stage2_seeds_ydec.txt,  scripts/train_ydecoder.py)
#   3. val completo de los 4 ajustes        (configs/queues/stage2_seeds_val.txt,   scripts/infer.py)
# Así cada semilla queda completa antes de empezar la siguiente (resultados parciales útiles si se corta).
#
#   GPU=0 scripts/launch.sh s2_seeds scripts/run_seeds.sh            # semillas 1 2 3 4
#   SEEDS="3 4" GPU=0 scripts/launch.sh s2_seeds scripts/run_seeds.sh # solo algunas
#
# Las líneas de cada semilla se toman de las colas con el patrón `seed=<N>` o `_s<N>_` / `_s<N>/`.
# Cada paso usa run_queue.sh: si una línea falla se registra y se sigue (el resumen queda en
# logs/<job>/queue_status.tsv). Relanzar es seguro: train, train_ydecoder e infer retoman o saltan lo completo.
# SIGTERM (jobs.sh stop) detiene el run en curso y la cadena.
# =============================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SEEDS="${SEEDS:-1 2 3 4}"
TMP="$ROOT/logs/${VLMFID_JOB:-run_seeds}/colas"
mkdir -p "$TMP"

STOP=0; CHILD=0
trap 'STOP=1; [[ $CHILD -gt 0 ]] && kill -TERM "$CHILD" 2>/dev/null' TERM INT

step() {   # step <script> <cola> <semilla> <etiqueta>
  # dos líneas: en un mismo `local`, los valores se expanden antes de asignar (tag aún no existiría)
  local script="$1" queue="$2" seed="$3" tag="$4"
  local sub="$TMP/${tag}_s${seed}.txt"
  grep -E "^[^#]*(seed=${seed}([[:space:]]|$)|_s${seed}[_/])" "$queue" > "$sub" || true
  if [[ ! -s "$sub" ]]; then
    echo "[seeds] ERROR: ninguna línea de $queue para la semilla $seed" >&2
    return 1
  fi
  echo; echo "########## semilla $seed — $tag ($(wc -l < "$sub") runs) $(date -Iseconds)"
  SCRIPT="$script" scripts/run_queue.sh "$sub" &
  CHILD=$!; wait "$CHILD"; local rc=$?
  if kill -0 "$CHILD" 2>/dev/null; then wait "$CHILD"; rc=$?; fi
  CHILD=0
  return $rc
}

fails=0
for s in $SEEDS; do
  step scripts/train.py         configs/queues/stage2_seeds_train.txt "$s" ajuste || fails=$((fails + 1))
  [[ $STOP -eq 1 ]] && { echo "[seeds] detenida por señal"; exit 143; }
  step scripts/train_ydecoder.py configs/queues/stage2_seeds_ydec.txt  "$s" ydecoder || fails=$((fails + 1))
  [[ $STOP -eq 1 ]] && { echo "[seeds] detenida por señal"; exit 143; }
  step scripts/infer.py         configs/queues/stage2_seeds_val.txt   "$s" val || fails=$((fails + 1))
  [[ $STOP -eq 1 ]] && { echo "[seeds] detenida por señal"; exit 143; }
done

echo; echo "[seeds] fin: semillas $SEEDS, $fails pasos con algún error. Resumen: logs/${VLMFID_JOB:-}/queue_status.tsv"
echo "[seeds] puntaje: uv run --no-sync python scripts/score.py runs/seeds_s*_val --table etapa2_semillas"
exit $(( fails > 0 ? 1 : 0 ))
