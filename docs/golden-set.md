# Golden set de contagem gate/doca

Cada caso e um video licenciado ou do cliente com contagem manual independente.
Formato JSONL, um caso por linha:
{"case_id":"gate-001","video":"local/nao-versionado.mp4","expected":{"in":15,"out":5},"notes":"contagem manual de duas pessoas"}

Regras: split por camera e video, nunca por frame. Video de cliente nao entra no Git.
Meta inicial de piloto: MAPE ate 10 por cento, com vies reportado por direcao.
Exemplo sintetico em eval/golden-set.example.jsonl, nao mede desempenho real.
