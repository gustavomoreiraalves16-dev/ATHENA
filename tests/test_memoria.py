"""MemoriaAthena: contador de ids, compatibilidade com arquivos antigos e lock."""

import json
import threading

from memoria import MemoriaAthena


def _arquivo(tmp_path, dados):
    caminho = tmp_path / "memoria.json"
    caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    return str(caminho)


def test_arquivo_antigo_sem_contador_e_fato_sem_id(tmp_path):
    caminho = _arquivo(tmp_path, {"historico_conversas": [], "fatos": [
        {"id": "f001", "conteudo": "a", "data_hora": "01/12/2026 10:00:00", "fonte": "conversa"},
        {"id": "f005", "conteudo": "b", "data_hora": "01/12/2026 10:00:00", "fonte": "conversa"},
        {"conteudo": "sem id", "data_hora": "01/12/2026 10:00:00", "fonte": "usuario"},
    ]})
    m = MemoriaAthena(caminho)
    m.carregar()
    assert m.dados["fatos"][2]["id"] == "f006"
    assert m.adicionar_fato("c") == "f007"
    assert m.total_memorias() == 4            # o contador não conta como memória
    assert m.buscar("c")["fatos"]             # a busca ignora o contador


def test_contador_invalido_e_corrigido(tmp_path):
    for valor in ("abc", True, 1, None, -5):
        caminho = _arquivo(tmp_path, {"fatos": [{"id": "f010", "conteudo": "x"}], "proximo_id_fato": valor})
        m = MemoriaAthena(caminho)
        m.carregar()
        assert m.adicionar_fato("y") == "f011", valor


def test_contador_maior_que_os_ids_e_respeitado(tmp_path):
    caminho = _arquivo(tmp_path, {"fatos": [{"id": "f002", "conteudo": "x"}], "proximo_id_fato": 9})
    m = MemoriaAthena(caminho)
    m.carregar()
    assert m.adicionar_fato("y") == "f009"


def test_gravacoes_concorrentes_nao_corrompem(tmp_path):
    caminho = _arquivo(tmp_path, {})
    m = MemoriaAthena(caminho)
    m.carregar()

    def trabalho(n):
        for i in range(30):
            m.adicionar_fato(f"fato {n}-{i}")
            m.registrar_conversa(f"u{n}", f"a{i}")
            m.salvar()

    threads = [threading.Thread(target=trabalho, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    recarregada = MemoriaAthena(caminho)
    recarregada.carregar()
    ids = [f["id"] for f in recarregada.dados["fatos"]]
    assert len(ids) == 120 and len(set(ids)) == 120
    assert len(recarregada.dados["historico_conversas"]) == 120
