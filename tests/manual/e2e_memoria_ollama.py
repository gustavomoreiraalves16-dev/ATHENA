r"""Teste MANUAL de ponta a ponta da memória automática (item 6) com o Ollama REAL.

Não é coletado pelo pytest (não depende do Ollama nos testes automáticos). Rode quando quiser:
    .venv\Scripts\python.exe tests\manual\e2e_memoria_ollama.py

Copia o data/memoria.json para uma pasta temporária e trabalha só na cópia: o arquivo real
nunca é alterado. Precisa do Ollama rodando com o modelo configurado.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

PROJETO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL = os.path.join(PROJETO, "data", "memoria.json")
PASTA = tempfile.mkdtemp(prefix="athena_e2e_")
os.makedirs(os.path.join(PASTA, "data"))
if os.path.exists(REAL):
    shutil.copy(REAL, os.path.join(PASTA, "data", "memoria.json"))
else:
    with open(os.path.join(PASTA, "data", "memoria.json"), "w", encoding="utf-8") as f:
        json.dump({}, f)
os.chdir(PASTA)
RELATORIO = os.path.join(PASTA, "relatorio_e2e.json")
sys.path.insert(0, PROJETO)
assert os.path.abspath("data/memoria.json") != os.path.abspath(REAL), "estaria usando a memória real"
print(f"Pasta de teste (cópia da memória): {PASTA}")

# Começa com fatos vazios na cópia, para ver só o que esta conversa ensina.
d = json.load(open("data/memoria.json", encoding="utf-8"))
d["fatos"] = []
d.pop("proximo_id_fato", None)
json.dump(d, open("data/memoria.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

import servidor  # noqa: E402

rel = {"conversa": [], "ollama_ps": [], "verificacoes": []}


def checar(nome, cond, extra=""):
    rel["verificacoes"].append({"nome": nome, "ok": bool(cond), "extra": str(extra)[:300]})
    print(("OK    " if cond else "FALHA ") + nome + (f"  [{str(extra)[:200]}]" if extra else ""), flush=True)


def ollama_ps():
    try:
        saida = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as erro:  # noqa: BLE001
        saida = f"(falhou: {erro})"
    rel["ollama_ps"].append(saida)
    print("ollama ps:\n" + saida, flush=True)
    return saida


c = servidor.app.test_client()
with c.session_transaction() as s:
    s["autenticado"] = True
AP = servidor.APRENDIZADO
assert AP.motor.disponivel, "Ollama precisa estar rodando para a etapa 1"

conversa = [
    ("saudação", "Bom dia, ATHENA!"),
    ("fato", "Comecei nesta semana um estágio de PCM na Vale, na unidade de Tubarão."),
    ("geral", "O que é TPM?"),
    ("fato", "Minha rotina de treino agora é musculação de segunda a sexta, às 6h, antes da faculdade."),
    ("geral", "Qual a diferença entre manutenção preventiva e preditiva?"),
    ("fato", "Minha meta é lançar o SIGMA em 2027."),
    ("saudação", "Obrigado!"),
    ("geral/ATHENA pode falar de mim", "Me indica um livro sobre produtividade?"),
    ("geral", "Que dia é hoje?"),
    ("saudação", "Valeu, até mais tarde!"),
]

print("\n== Conversa simulada (Ollama real)", flush=True)
for i, (tipo, texto) in enumerate(conversa, start=1):
    fila_antes = AP._fila_extracao.unfinished_tasks
    t0 = time.monotonic()
    r = c.post("/mensagem", json={"mensagem": texto}).get_json()
    dt = time.monotonic() - t0
    rel["conversa"].append({"n": i, "tipo": tipo, "gustavo": texto, "athena": r["resposta"],
                            "segundos": round(dt, 2), "extracoes_pendentes_ao_enviar": fila_antes})
    print(f"\n[{i}] ({tipo}) Gustavo: {texto}\n    ATHENA ({dt:.1f}s, extrações pendentes ao enviar: {fila_antes}): "
          f"{r['resposta'][:220]}", flush=True)
    if i == 4:
        ollama_ps()   # no meio da conversa, com extração em andamento

print("\nAguardando a fila de extração terminar...", flush=True)
t0 = time.monotonic()
AP._fila_extracao.join()
rel["espera_fila_final_s"] = round(time.monotonic() - t0, 1)
ollama_ps()

fatos = servidor.MEMORIA.fatos_recentes(1000)
rel["fatos_guardados"] = fatos
print("\n== Fatos guardados:", flush=True)
for f in fatos:
    print(f"   {f['id']} ({f['fonte']}): {f['conteudo']}", flush=True)

texto_fatos = " ".join(f["conteudo"].lower() for f in fatos)
checar("guardou o estágio", "estágio" in texto_fatos or "estagio" in texto_fatos, texto_fatos)
checar("guardou a rotina de treino", "muscula" in texto_fatos or "trein" in texto_fatos)
checar("guardou a meta do SIGMA 2027", "sigma" in texto_fatos and "2027" in texto_fatos)
proibidos = ["tpm", "preditiva", "preventiva", "livro", "produtividade", "dia é hoje", "bom dia"]
checar("nada veio das perguntas gerais nem das saudações", not any(p in texto_fatos for p in proibidos),
       [p for p in proibidos if p in texto_fatos])
checar("todos com fonte conversa e id fNNN", all(f["fonte"] == "conversa" and f["id"].startswith("f") for f in fatos))

print("\n== Comandos", flush=True)
r = c.post("/mensagem", json={"mensagem": "!lembrar Gustavo prefere respostas diretas."}).get_json()["resposta"]
checar("!lembrar", r.startswith("Guardado como"), r)
id_lembrado = r.split("`")[1]
r = c.post("/mensagem", json={"mensagem": "!memorias"}).get_json()["resposta"]
rel["memorias"] = r
checar("!memorias lista o fato do !lembrar", id_lembrado in r and "prefere respostas diretas" in r)
primeiro = fatos[0]["id"] if fatos else None
if primeiro:
    r = c.post("/mensagem", json={"mensagem": f"!esquecer {primeiro}"}).get_json()["resposta"]
    checar("!esquecer", "esqueci" in r and primeiro not in [x["id"] for x in servidor.MEMORIA.fatos_recentes(1000)], r)
r = c.post("/mensagem", json={"mensagem": "!status"}).get_json()["resposta"]
rel["status"] = r
checar("!status com fatos", f"Fatos guardados: {servidor.MEMORIA.total_fatos()}" in r, r)

print("\n== Feedback sem duplicar", flush=True)
hist = servidor.MEMORIA.dados["historico_conversas"]
ultima = rel["conversa"][2]   # "O que é TPM?"
n = len(hist)
c.post("/feedback", json={"mensagem": ultima["gustavo"], "resposta": ultima["athena"], "aprovado": True})
entrada = [h for h in hist if h["usuario"] == ultima["gustavo"]][-1]
checar("Boa resposta atualiza a entrada (sem nova linha)", len(hist) == n and entrada["feedback"] == "s")
c.post("/feedback", json={"mensagem": ultima["gustavo"], "resposta": ultima["athena"],
                          "correta": "TPM é Manutenção Produtiva Total.", "aprovado": False})
checar("Corrigir atualiza a mesma entrada", len(hist) == n and entrada["feedback"] == "n"
       and entrada["resposta_correta"] == "TPM é Manutenção Produtiva Total.")

print("\n== Reinício simulado (recria o app a partir da cópia gravada)", flush=True)
esperado = [(x["gustavo"], x["athena"][:1500]) for x in rel["conversa"]][-6:]
servidor = importlib.reload(servidor)
recuperado = list(servidor.APRENDIZADO._historico_recente)
rel["historico_recuperado"] = recuperado
checar("recuperou as últimas 6 trocas após reiniciar", recuperado == esperado,
       f"{len(recuperado)} trocas; última: {recuperado[-1][0] if recuperado else None}")
checar("fatos sobreviveram ao reinício", servidor.MEMORIA.total_fatos() == len(fatos))   # -1 esquecido +1 lembrado

tempos = [x["segundos"] for x in rel["conversa"]]
rel["tempo_medio_s"] = round(sum(tempos) / len(tempos), 2)
rel["tempo_max_s"] = max(tempos)
print(f"\nTempo de resposta: médio {rel['tempo_medio_s']}s, máximo {rel['tempo_max_s']}s", flush=True)
gpu = [p for p in rel["ollama_ps"] if "100% GPU" in p]
checar("ollama ps: modelo 100% na GPU", len(gpu) == len(rel["ollama_ps"]) and gpu, rel["ollama_ps"])

ok = sum(v["ok"] for v in rel["verificacoes"])
print(f"\nRESULTADO: {ok}/{len(rel['verificacoes'])} verificações OK", flush=True)
json.dump(rel, open(RELATORIO, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"Relatório: {RELATORIO}")
