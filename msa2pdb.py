#!/usr/bin/env python3
"""
msa2pdb.py - projeta variacao/conservacao de um MSA no B-factor de uma estrutura PDB.

Calcula escores de conservacao por coluna do alinhamento, mapeia-os para os
residuos de uma cadeia de um arquivo PDB e grava o resultado na coluna de
B-factor, junto com scripts prontos de coloracao para PyMOL e ChimeraX.

Por padrao projeta VARIACAO (1 - conservacao): as posicoes que variam recebem
valores altos e as cores de destaque. Use --represent conservation para o
inverso.

Diferente do ConSurf, os escores NAO sao renormalizados pela distribuicao de
escores da propria proteina: uma coluna e pontuada apenas pelo seu proprio
conteudo, de modo que os valores sao comparaveis entre proteinas e entre
execucoes. Em 'identity' e 'entropy' uma coluna invariante recebe exatamente
1.0; em 'jsd' e 'blosum' o valor maximo depende tambem do aminoacido, porque
essas metricas comparam a coluna com uma distribuicao de fundo (uma coluna
invariante de um residuo raro diverge mais do fundo do que uma de residuo
comum).

Em compensacao, cabe ao usuario julgar se o alinhamento tem diversidade
suficiente para a pergunta - por isso o script imprime diagnosticos de
redundancia (Neff, identidade media par-a-par) e emite avisos.

O B-factor gravado e sempre o escore absoluto (comparavel entre proteinas),
seja de variacao (padrao) ou de conservacao (--represent). A visualizacao,
porem, e relativa por padrao: o gradiente de cor e esticado sobre o intervalo
de escores efetivamente observado na cadeia, para realcar as posicoes que
variam (use --color-range absolute para a faixa fixa 0..1). A paleta e
escolhida com --palette e os scripts trazem uma barra de escala.

A estrutura de entrada pode ser PDB ou mmCIF (.cif). Por padrao a saida sai em
PDB (mmCIF e convertido); use --out-format same para manter o formato de
entrada. Ha ainda o modo --color-only, que dispensa alinhamento e apenas gera
um .pml colorindo a estrutura pela propria coluna de B-factor (util, p.ex.,
para pintar pLDDT de modelos do AlphaFold com --palette plddt).

Dependencias: numpy. Nada mais. Para gerar a sessao .pse (--pse) e preciso ter
o PyMOL instalado e acessivel na linha de comando.

Uso minimo:
    python msa2pdb.py -m alinhamento.fasta -s estrutura.pdb -c A -o saida

Exemplos:
    # metrica de entropia, sem ponderacao de sequencias
    python msa2pdb.py -m aln.fa -s 1abc.pdb -c A --metric entropy \\
        --weighting none -o resultado

    # remove redundancia acima de 90% de identidade antes de calcular
    python msa2pdb.py -m aln.fa -s 1abc.pdb -c A --max-identity 0.9 -o resultado

    # escolhe explicitamente a sequencia do MSA que corresponde a estrutura
    python msa2pdb.py -m aln.fa -s 1abc.pdb -c A --seq-id sp_P12345 -o resultado

    # paleta estilo seaborn e geracao da sessao .pse do PyMOL
    python msa2pdb.py -m aln.fa -s 1abc.pdb -c A --palette viridis --pse -o resultado

    # entrada mmCIF (a saida tambem sai em .cif)
    python msa2pdb.py -m aln.fa -s modelo.cif -c A -o resultado

    # so colorir pela coluna de B-factor (sem alinhamento); ex.: pLDDT AlphaFold
    python msa2pdb.py -s modelo.cif --color-only --palette plddt \\
        --color-range absolute
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------

AA = "ARNDCQEGHILKMFPSTWYV"
AA_INDEX = {a: i for i, a in enumerate(AA)}
GAP_CHARS = set("-.~ ")

# Frequencias de fundo do BLOSUM62 (Capra & Singh 2007, Bioinformatics 23:1875)
BACKGROUND = np.array([
    0.078, 0.051, 0.041, 0.052, 0.024, 0.034, 0.059, 0.083, 0.025, 0.062,
    0.092, 0.056, 0.024, 0.044, 0.043, 0.059, 0.055, 0.014, 0.034, 0.072,
])
BACKGROUND = BACKGROUND / BACKGROUND.sum()

# BLOSUM62, ordem AA acima
_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
BLOSUM62 = np.array(
    [[float(v) for v in row.split()] for row in _BLOSUM62_ROWS.strip().split("\n")]
)

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    # variantes e residuos modificados comuns
    "MSE": "M", "SEC": "C", "PYL": "K", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "HID": "H", "HIE": "H", "HIP": "H", "ASH": "D",
    "GLH": "E", "LYN": "K", "TYS": "Y", "SEP": "S", "TPO": "T", "PTR": "Y",
    "MLY": "K", "M3L": "K", "CSO": "C", "CME": "C", "KCX": "K", "LLP": "K",
    "PCA": "E", "ABA": "A", "ORN": "K", "DAL": "A", "FME": "M", "NLE": "L",
    "AYA": "A", "SAC": "S", "TRO": "W", "OCS": "C", "CSD": "C", "CAS": "C",
}


# --------------------------------------------------------------------------
# Escalas de cor (paletas estilo matplotlib/seaborn)
# --------------------------------------------------------------------------
#
# Cada paleta e uma lista de cores hex, do escore mais baixo (variavel) ao mais
# alto (conservado). Sequenciais mapeiam variavel->conservado como escuro->claro
# (ou vice-versa); divergentes usam extremos frios/quentes com neutro no meio.
# O sufixo '_r' em --palette inverte qualquer paleta.
#
# Os valores foram amostrados dos colormaps de matplotlib/seaborn (7 ancoras),
# de modo que o script continua dependendo apenas de numpy em tempo de execucao.

PALETTES: Dict[str, List[str]] = {
    # padrao historico do script (ConSurf-like): variavel=ciano, conservado=salmao
    "conservation": ["#00ffff", "#ffffff", "#9a3737"],
    # sequenciais
    "viridis": ["#440154", "#443983", "#31688e", "#21918c", "#35b779", "#90d743", "#fde725"],
    "magma":   ["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078", "#fcfdbf"],
    "plasma":  ["#0d0887", "#5c01a6", "#9c179e", "#cc4778", "#ed7953", "#fdb42f", "#f0f921"],
    "inferno": ["#000004", "#320a5e", "#781c6d", "#bc3754", "#ed6925", "#fbb61a", "#fcffa4"],
    "cividis": ["#00224e", "#2a3f6d", "#575d6d", "#7d7c78", "#a59c74", "#d2c060", "#fee838"],
    "turbo":   ["#30123b", "#4685fa", "#1ae4b6", "#a4fc3c", "#faba39", "#e4450a", "#7a0403"],
    "rocket":  ["#03051a", "#3f1b43", "#841e5a", "#cb1b4f", "#f06043", "#f6ab83", "#faebdd"],
    "mako":    ["#0b0405", "#332345", "#40498e", "#357ba3", "#38aaac", "#79d6ae", "#def5e5"],
    "flare":   ["#edb081", "#e98768", "#de5d5c", "#c14168", "#9a3670", "#722c6e", "#4b2362"],
    "crest":   ["#a5cd90", "#76b791", "#509e90", "#33858d", "#1d6c8a", "#234f81", "#2c3172"],
    # divergentes
    "coolwarm": ["#3b4cc0", "#6f92f3", "#aac7fd", "#dddcdc", "#f7b89c", "#e7745b", "#b40426"],
    "rdbu":     ["#053061", "#3783bb", "#a7d0e4", "#f7f6f6", "#f7b799", "#c94741", "#67001f"],
    "spectral": ["#9e0142", "#e95c47", "#fdbf6f", "#ffffbe", "#bfe5a0", "#54aead", "#5e4fa2"],
    "vlag":     ["#2369bd", "#7896c1", "#bdc6d7", "#faf5f4", "#e1b9b6", "#c67875", "#a9373b"],
    "icefire":  ["#bde7db", "#4798ce", "#444282", "#1f1e1e", "#782c3f", "#e25f33", "#ffd4ac"],
    # esquema de confianca pLDDT do AlphaFold (valor baixo -> alto):
    # <50 laranja, 50-70 amarelo, 70-90 ciano, >90 azul. Use com
    # --color-range absolute (--bfactor-scale 100) para os limiares corretos.
    "plddt":    ["#ff7d45", "#ffdb13", "#65cbf3", "#0053d6"],
}


def _hex_to_rgb01(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def resolve_palette(name: str) -> List[str]:
    """Devolve as cores hex de uma paleta; o sufixo '_r' inverte a ordem."""
    key = name.lower()
    reverse = key.endswith("_r")
    if reverse:
        key = key[:-2]
    if key not in PALETTES:
        raise ValueError(
            f"paleta '{name}' desconhecida; disponiveis: "
            f"{', '.join(sorted(PALETTES))} (sufixo _r inverte, ex.: viridis_r)"
        )
    colors = list(PALETTES[key])
    if reverse:
        colors.reverse()
    return colors


# --------------------------------------------------------------------------
# Leitura do alinhamento
# --------------------------------------------------------------------------

def read_alignment(path: str) -> Tuple[List[str], List[str]]:
    """Le FASTA, Clustal ou Stockholm. Devolve (nomes, sequencias alinhadas)."""
    with open(path, "r") as fh:
        text = fh.read()
    if not text.strip():
        raise ValueError(f"arquivo de alinhamento vazio: {path}")

    first = text.lstrip()[0]
    head = text.lstrip()[:20].upper()
    if first == ">":
        names, seqs = _read_fasta(text)
    elif head.startswith("# STOCKHOLM"):
        names, seqs = _read_stockholm(text)
    elif head.startswith("CLUSTAL") or head.startswith("MUSCLE"):
        names, seqs = _read_clustal(text)
    else:
        raise ValueError(
            "formato de alinhamento nao reconhecido; use FASTA, Clustal ou Stockholm"
        )

    if len(seqs) < 2:
        raise ValueError("o alinhamento precisa conter ao menos 2 sequencias")
    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(
            "as sequencias tem comprimentos diferentes; o arquivo nao esta alinhado "
            f"(comprimentos observados: {sorted(lengths)})"
        )
    return names, seqs


def _read_fasta(text: str) -> Tuple[List[str], List[str]]:
    names: List[str] = []
    chunks: List[List[str]] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        if line.startswith(">"):
            names.append(line[1:].strip())
            chunks.append([])
        elif chunks:
            chunks[-1].append(line.strip())
    return names, ["".join(c).upper() for c in chunks]


def _read_clustal(text: str) -> Tuple[List[str], List[str]]:
    order: List[str] = []
    blocks: Dict[str, List[str]] = {}
    for line in text.splitlines()[1:]:
        if not line.strip() or line[0].isspace():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name, seq = parts[0], parts[1]
        if name not in blocks:
            blocks[name] = []
            order.append(name)
        blocks[name].append(seq.upper())
    return order, ["".join(blocks[n]) for n in order]


def _read_stockholm(text: str) -> Tuple[List[str], List[str]]:
    order: List[str] = []
    blocks: Dict[str, List[str]] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("//"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        name, seq = parts
        if name not in blocks:
            blocks[name] = []
            order.append(name)
        blocks[name].append(seq.upper())
    return order, ["".join(blocks[n]) for n in order]


def encode_alignment(seqs: Sequence[str]) -> np.ndarray:
    """Codifica o MSA como matriz int8: 0-19 aminoacidos, -1 gap/desconhecido."""
    n, length = len(seqs), len(seqs[0])
    mat = np.full((n, length), -1, dtype=np.int8)
    for i, seq in enumerate(seqs):
        for j, ch in enumerate(seq):
            idx = AA_INDEX.get(ch)
            if idx is not None:
                mat[i, j] = idx
    return mat


# --------------------------------------------------------------------------
# Redundancia e ponderacao de sequencias
# --------------------------------------------------------------------------

def pairwise_identity(a: np.ndarray, b: np.ndarray) -> float:
    """Identidade sobre posicoes em que ambas as sequencias tem residuo."""
    both = (a >= 0) & (b >= 0)
    n = int(both.sum())
    if n == 0:
        return 0.0
    return float((a[both] == b[both]).sum()) / n


def greedy_cluster(mat: np.ndarray, threshold: float) -> Tuple[List[int], np.ndarray]:
    """Agrupamento guloso por identidade. Devolve (representantes, rotulos)."""
    n = mat.shape[0]
    reps: List[int] = []
    labels = np.full(n, -1, dtype=int)
    for i in range(n):
        assigned = False
        for k, r in enumerate(reps):
            if pairwise_identity(mat[i], mat[r]) >= threshold:
                labels[i] = k
                assigned = True
                break
        if not assigned:
            labels[i] = len(reps)
            reps.append(i)
    return reps, labels


def mean_pairwise_identity(mat: np.ndarray, max_pairs: int = 20000,
                           seed: int = 0) -> float:
    n = mat.shape[0]
    total_pairs = n * (n - 1) // 2
    rng = np.random.default_rng(seed)
    if total_pairs <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pairs = []
        seen = set()
        while len(pairs) < max_pairs:
            i, j = rng.integers(0, n, 2)
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
    vals = [pairwise_identity(mat[i], mat[j]) for i, j in pairs]
    return float(np.mean(vals)) if vals else 1.0


def henikoff_weights(mat: np.ndarray) -> np.ndarray:
    """Pesos position-based de Henikoff & Henikoff (1994), gap como 21o simbolo."""
    n, length = mat.shape
    w = np.zeros(n, dtype=float)
    sym = np.where(mat < 0, 20, mat)  # 20 == gap
    for j in range(length):
        col = sym[:, j]
        counts = np.bincount(col, minlength=21)
        r = int((counts > 0).sum())
        if r == 0:
            continue
        w += 1.0 / (r * counts[col])
    total = w.sum()
    return w / total if total > 0 else np.full(n, 1.0 / n)


def cluster_weights(mat: np.ndarray, threshold: float) -> np.ndarray:
    """Peso 1/tamanho_do_cluster, agrupando por identidade (estilo PSI-BLAST)."""
    _, labels = greedy_cluster(mat, threshold)
    sizes = np.bincount(labels)
    w = 1.0 / sizes[labels]
    return w / w.sum()


# --------------------------------------------------------------------------
# Metricas de conservacao
# --------------------------------------------------------------------------

def column_frequencies(mat: np.ndarray, weights: np.ndarray
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Devolve (freq 20xL normalizada sobre nao-gaps, fracao ponderada de gaps)."""
    n, length = mat.shape
    freqs = np.zeros((length, 20), dtype=float)
    gap_frac = np.zeros(length, dtype=float)
    for j in range(length):
        col = mat[:, j]
        ok = col >= 0
        gap_frac[j] = float(weights[~ok].sum())
        if not ok.any():
            continue
        f = np.bincount(col[ok], weights=weights[ok], minlength=20)
        s = f.sum()
        if s > 0:
            freqs[j] = f / s
    return freqs, gap_frac


def score_identity(freqs: np.ndarray) -> np.ndarray:
    return freqs.max(axis=1)


def score_entropy(freqs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(freqs > 0, freqs * np.log(freqs), 0.0)
    h = -terms.sum(axis=1)
    return 1.0 - h / math.log(20)


def score_jsd(freqs: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """Divergencia de Jensen-Shannon contra o fundo (Capra & Singh 2007)."""
    p = freqs
    q = BACKGROUND[None, :]
    r = lam * p + (1 - lam) * q
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p > 0, p * np.log(p / r), 0.0).sum(axis=1)
        t2 = np.where(q > 0, q * np.log(q / r), 0.0).sum(axis=1)
    jsd = lam * t1 + (1 - lam) * t2
    return np.clip(jsd / math.log(2), 0.0, 1.0)


def score_blosum(freqs: np.ndarray) -> np.ndarray:
    """Escore soma-de-pares BLOSUM62 ponderado, reescalado para [0,1].

    Reescalonamento linear a partir dos extremos globais da matriz (-4 a 11);
    e uma normalizacao grosseira, adequada para ordenacao relativa, nao para
    interpretacao absoluta como as demais metricas.
    """
    sp = np.einsum("ij,jk,ik->i", freqs, BLOSUM62, freqs)
    lo, hi = BLOSUM62.min(), BLOSUM62.max()
    return np.clip((sp - lo) / (hi - lo), 0.0, 1.0)


METRICS = {
    "identity": score_identity,
    "entropy": score_entropy,
    "jsd": score_jsd,
    "blosum": score_blosum,
}


# --------------------------------------------------------------------------
# Leitura da estrutura
# --------------------------------------------------------------------------

class Residue:
    __slots__ = ("chain", "resseq", "icode", "resname", "aa", "key")

    def __init__(self, chain: str, resseq: int, icode: str, resname: str):
        self.chain = chain
        self.resseq = resseq
        self.icode = icode
        self.resname = resname
        self.aa = THREE_TO_ONE.get(resname, "X")
        self.key = (chain, resseq, icode)


def read_pdb_residues(path: str, chain: str) -> List[Residue]:
    """Extrai residuos da cadeia pedida, em ordem, do primeiro MODEL."""
    residues: List[Residue] = []
    seen = set()
    in_first_model = True
    with open(path, "r") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                in_first_model = not seen  # o primeiro MODEL encontrado
            elif rec == "ENDMDL":
                if seen:
                    break
            elif rec in ("ATOM  ", "HETATM") and in_first_model:
                ch = line[21]
                if ch != chain:
                    continue
                resname = line[17:20].strip().upper()
                if resname not in THREE_TO_ONE:
                    continue  # agua, ligantes, ions
                altloc = line[16]
                if altloc not in (" ", "A"):
                    continue
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                icode = line[26]
                key = (ch, resseq, icode)
                if key in seen:
                    continue
                seen.add(key)
                residues.append(Residue(ch, resseq, icode, resname))
    return residues


def list_chains(path: str) -> List[str]:
    chains: List[str] = []
    with open(path, "r") as fh:
        for line in fh:
            if line[:6] in ("ATOM  ", "HETATM"):
                ch = line[21]
                if ch not in chains:
                    chains.append(ch)
    return chains


# --- mmCIF ----------------------------------------------------------------

def detect_structure_format(path: str) -> str:
    """Devolve 'cif' ou 'pdb' pela extensao, com fallback pelo conteudo."""
    low = path.lower()
    if low.endswith((".cif", ".mmcif")):
        return "cif"
    if low.endswith((".pdb", ".ent")):
        return "pdb"
    try:
        with open(path, "r") as fh:
            head = fh.read(4096)
    except OSError:
        return "pdb"
    if "_atom_site." in head or head.lstrip().startswith("data_"):
        return "cif"
    return "pdb"


def _cif_tokenize(line: str) -> List[str]:
    """Separa uma linha de dados mmCIF em tokens, respeitando aspas simples/duplas."""
    toks: List[str] = []
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t":
            i += 1
            continue
        if c in "'\"":
            q = c
            i += 1
            start = i
            while i < n and line[i] != q:
                i += 1
            toks.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and line[i] not in " \t":
                i += 1
            toks.append(line[start:i])
    return toks


def _cif_quote(tok: str) -> str:
    if tok == "":
        return "."
    if any(c.isspace() for c in tok) or tok[0] in "'\"":
        return "'" + tok + "'"
    return tok


def _locate_cif_atom_site(lines: List[str]
                          ) -> Tuple[Dict[str, int], List[str], int, int]:
    """Acha o loop _atom_site. Devolve (tag->indice, tags, inicio, fim) das linhas
    de dados (fim exclusivo)."""
    n = len(lines)
    i = 0
    while i < n:
        if lines[i].strip() == "loop_":
            j = i + 1
            loop_tags: List[str] = []
            while j < n and lines[j].lstrip().startswith("_"):
                loop_tags.append(lines[j].strip())
                j += 1
            if loop_tags and loop_tags[0].startswith("_atom_site."):
                data_start = j
                while j < n:
                    s = lines[j].strip()
                    if (s in ("", "#", "loop_") or s.startswith("_")
                            or s.startswith("data_")):
                        break
                    j += 1
                cols = {t: k for k, t in enumerate(loop_tags)}
                return cols, loop_tags, data_start, j
            i = j
        else:
            i += 1
    return {}, [], 0, 0


def _cif_col(cols: Dict[str, int], *names: str) -> Optional[int]:
    for nm in names:
        if nm in cols:
            return cols[nm]
    return None


def _read_cif_atom_site(path: str) -> Tuple[Dict[str, int], List[List[str]]]:
    with open(path, "r") as fh:
        lines = fh.readlines()
    cols, _tags, ds, de = _locate_cif_atom_site(lines)
    rows = [_cif_tokenize(lines[k].rstrip("\n")) for k in range(ds, de)]
    return cols, rows


def read_cif_residues(path: str, chain: str) -> List[Residue]:
    """Extrai residuos proteicos da cadeia pedida do primeiro modelo (mmCIF)."""
    cols, rows = _read_cif_atom_site(path)
    ci_chain = _cif_col(cols, "_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    ci_seq = _cif_col(cols, "_atom_site.auth_seq_id", "_atom_site.label_seq_id")
    ci_comp = _cif_col(cols, "_atom_site.label_comp_id", "_atom_site.auth_comp_id")
    ci_ins = _cif_col(cols, "_atom_site.pdbx_PDB_ins_code")
    ci_alt = _cif_col(cols, "_atom_site.label_alt_id")
    ci_model = _cif_col(cols, "_atom_site.pdbx_PDB_model_num")
    if ci_chain is None or ci_seq is None or ci_comp is None:
        return []
    residues: List[Residue] = []
    seen = set()
    first_model: Optional[str] = None
    for r in rows:
        if max(ci_chain, ci_seq, ci_comp) >= len(r):
            continue
        if ci_model is not None and ci_model < len(r):
            mdl = r[ci_model]
            if first_model is None:
                first_model = mdl
            elif mdl != first_model:
                continue
        ch = r[ci_chain]
        if ch != chain:
            continue
        comp = r[ci_comp].upper()
        if comp not in THREE_TO_ONE:
            continue
        if ci_alt is not None and ci_alt < len(r) and r[ci_alt] not in (".", "?", "A"):
            continue
        try:
            resseq = int(r[ci_seq])
        except ValueError:
            continue
        icode = " "
        if ci_ins is not None and ci_ins < len(r):
            v = r[ci_ins]
            icode = " " if v in (".", "?") else v
        key = (ch, resseq, icode)
        if key in seen:
            continue
        seen.add(key)
        residues.append(Residue(ch, resseq, icode, comp))
    return residues


def list_chains_cif(path: str) -> List[str]:
    cols, rows = _read_cif_atom_site(path)
    ci_chain = _cif_col(cols, "_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    ci_model = _cif_col(cols, "_atom_site.pdbx_PDB_model_num")
    if ci_chain is None:
        return []
    chains: List[str] = []
    first_model: Optional[str] = None
    for r in rows:
        if ci_chain >= len(r):
            continue
        if ci_model is not None and ci_model < len(r):
            m = r[ci_model]
            if first_model is None:
                first_model = m
            elif m != first_model:
                continue
        ch = r[ci_chain]
        if ch not in chains:
            chains.append(ch)
    return chains


# --- interface unificada pdb/cif ------------------------------------------

def structure_chains(path: str) -> List[str]:
    if detect_structure_format(path) == "cif":
        return list_chains_cif(path)
    return list_chains(path)


def read_structure_residues(path: str, chain: str) -> List[Residue]:
    if detect_structure_format(path) == "cif":
        return read_cif_residues(path, chain)
    return read_pdb_residues(path, chain)


# --------------------------------------------------------------------------
# Alinhamento estrutura <-> sequencia do MSA
# --------------------------------------------------------------------------

def needleman_wunsch(s1: str, s2: str, gap_open: float = -11.0,
                     gap_extend: float = -1.0) -> List[Tuple[Optional[int], Optional[int]]]:
    """Alinhamento global com gaps afins. Devolve pares de indices (i, j)."""
    n, m = len(s1), len(s2)
    neg = -1e9
    M = np.full((n + 1, m + 1), neg)
    X = np.full((n + 1, m + 1), neg)   # gap em s2
    Y = np.full((n + 1, m + 1), neg)   # gap em s1
    ptrM = np.zeros((n + 1, m + 1), dtype=np.int8)
    ptrX = np.zeros((n + 1, m + 1), dtype=np.int8)
    ptrY = np.zeros((n + 1, m + 1), dtype=np.int8)

    M[0, 0] = 0.0
    for i in range(1, n + 1):
        X[i, 0] = gap_open + (i - 1) * gap_extend
        ptrX[i, 0] = 1
    for j in range(1, m + 1):
        Y[0, j] = gap_open + (j - 1) * gap_extend
        ptrY[0, j] = 2

    idx1 = [AA_INDEX.get(c, -1) for c in s1]
    idx2 = [AA_INDEX.get(c, -1) for c in s2]

    for i in range(1, n + 1):
        a = idx1[i - 1]
        for j in range(1, m + 1):
            b = idx2[j - 1]
            sub = BLOSUM62[a, b] if (a >= 0 and b >= 0) else (-1.0 if a != b else 1.0)
            best, src = M[i - 1, j - 1], 0
            if X[i - 1, j - 1] > best:
                best, src = X[i - 1, j - 1], 1
            if Y[i - 1, j - 1] > best:
                best, src = Y[i - 1, j - 1], 2
            M[i, j] = best + sub
            ptrM[i, j] = src

            o, e = M[i - 1, j] + gap_open, X[i - 1, j] + gap_extend
            if o >= e:
                X[i, j], ptrX[i, j] = o, 0
            else:
                X[i, j], ptrX[i, j] = e, 1

            o, e = M[i, j - 1] + gap_open, Y[i, j - 1] + gap_extend
            if o >= e:
                Y[i, j], ptrY[i, j] = o, 0
            else:
                Y[i, j], ptrY[i, j] = e, 2

    state = int(np.argmax([M[n, m], X[n, m], Y[n, m]]))
    i, j = n, m
    pairs: List[Tuple[Optional[int], Optional[int]]] = []
    while i > 0 or j > 0:
        if state == 0:
            pairs.append((i - 1, j - 1))
            state = int(ptrM[i, j])
            i, j = i - 1, j - 1
        elif state == 1:
            pairs.append((i - 1, None))
            state = int(ptrX[i, j])
            i -= 1
        else:
            pairs.append((None, j - 1))
            state = int(ptrY[i, j])
            j -= 1
        if i == 0 and j > 0:
            state = 2
        elif j == 0 and i > 0:
            state = 1
    pairs.reverse()
    return pairs


def map_structure_to_columns(struct_seq: str, query_aligned: str
                             ) -> Tuple[Dict[int, int], float]:
    """Mapeia indice do residuo na estrutura -> coluna do MSA.

    Devolve tambem a identidade do alinhamento estrutura/sequencia, util como
    verificacao de que a sequencia escolhida corresponde mesmo a cadeia.
    """
    col_of_ungapped: List[int] = []
    ungapped_chars: List[str] = []
    for col, ch in enumerate(query_aligned):
        if ch not in GAP_CHARS:
            col_of_ungapped.append(col)
            ungapped_chars.append(ch)
    query_seq = "".join(ungapped_chars)

    mapping: Dict[int, int] = {}
    pos = query_seq.find(struct_seq)
    if pos >= 0:  # caminho rapido: correspondencia exata
        for i in range(len(struct_seq)):
            mapping[i] = col_of_ungapped[pos + i]
        return mapping, 1.0

    pairs = needleman_wunsch(struct_seq, query_seq)
    matches = aligned = 0
    for i, j in pairs:
        if i is None or j is None:
            continue
        aligned += 1
        if struct_seq[i] == query_seq[j]:
            matches += 1
        mapping[i] = col_of_ungapped[j]
    identity = matches / aligned if aligned else 0.0
    return mapping, identity


def pick_query_sequence(names: Sequence[str], seqs: Sequence[str], mat: np.ndarray,
                        struct_seq: str, seq_id: Optional[str],
                        seq_index: Optional[int]) -> int:
    if seq_index is not None:
        if not 1 <= seq_index <= len(seqs):
            raise ValueError(f"--seq-index fora do intervalo 1..{len(seqs)}")
        return seq_index - 1
    if seq_id is not None:
        exact = [i for i, n in enumerate(names) if n == seq_id]
        if exact:
            return exact[0]
        partial = [i for i, n in enumerate(names) if seq_id in n]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise ValueError(
                f"--seq-id '{seq_id}' e ambiguo: {[names[i] for i in partial][:5]}"
            )
        raise ValueError(f"--seq-id '{seq_id}' nao encontrado no alinhamento")

    # escolha automatica: maior identidade com a sequencia da estrutura
    struct_idx = np.array([AA_INDEX.get(c, -1) for c in struct_seq], dtype=np.int8)
    best_i, best_score = 0, -1.0
    for i in range(mat.shape[0]):
        row = mat[i][mat[i] >= 0]
        common = min(len(row), len(struct_idx))
        if common == 0:
            continue
        # comparacao barata baseada em composicao + prefixo
        pref = float((row[:common] == struct_idx[:common]).sum()) / common
        comp_a = np.bincount(row, minlength=20) / max(len(row), 1)
        comp_b = np.bincount(struct_idx[struct_idx >= 0], minlength=20) / max(
            int((struct_idx >= 0).sum()), 1)
        comp = 1.0 - 0.5 * float(np.abs(comp_a - comp_b).sum())
        score = 0.5 * pref + 0.5 * comp
        if score > best_score:
            best_i, best_score = i, score
    return best_i


# --------------------------------------------------------------------------
# Escrita das saidas
# --------------------------------------------------------------------------

def write_pdb(in_path: str, out_path: str, chain: str,
              bfactors: Dict[Tuple[str, int, str], float],
              missing: float, keep_others: bool,
              score_label: str = "conservacao") -> None:
    with open(in_path, "r") as fin, open(out_path, "w") as fout:
        fout.write(
            f"REMARK 500 B-FACTOR SUBSTITUIDO POR ESCORE DE "
            f"{score_label.upper()} (msa2pdb.py)\n"
        )
        for line in fin:
            rec = line[:6]
            if rec in ("ATOM  ", "HETATM"):
                ch = line[21]
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    fout.write(line)
                    continue
                key = (ch, resseq, line[26])
                if ch == chain and key in bfactors:
                    val = bfactors[key]
                elif ch != chain and not keep_others:
                    continue
                else:
                    val = missing
                fout.write(f"{line[:60]}{val:6.2f}{line[66:]}")
            else:
                fout.write(line)


def write_cif(in_path: str, out_path: str, chain: str,
              bfactors: Dict[Tuple[str, int, str], float],
              missing: float, keep_others: bool,
              score_label: str = "conservacao") -> None:
    """Reescreve o B_iso_or_equiv do loop _atom_site (mmCIF), preservando o resto."""
    with open(in_path, "r") as fin:
        lines = fin.readlines()
    cols, _tags, ds, de = _locate_cif_atom_site(lines)
    ci_chain = _cif_col(cols, "_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    ci_seq = _cif_col(cols, "_atom_site.auth_seq_id", "_atom_site.label_seq_id")
    ci_ins = _cif_col(cols, "_atom_site.pdbx_PDB_ins_code")
    ci_b = _cif_col(cols, "_atom_site.B_iso_or_equiv")
    if ci_b is None:
        raise ValueError(
            f"o mmCIF {in_path} nao tem coluna _atom_site.B_iso_or_equiv; "
            "nao ha onde gravar os escores")
    comment_written = False
    with open(out_path, "w") as fout:
        for idx, line in enumerate(lines):
            if ds <= idx < de:
                toks = _cif_tokenize(line.rstrip("\n"))
                if len(toks) <= ci_b:
                    fout.write(line)
                    continue
                ch = toks[ci_chain] if ci_chain is not None and ci_chain < len(toks) else ""
                try:
                    rs: Optional[int] = int(toks[ci_seq]) if (
                        ci_seq is not None and ci_seq < len(toks)) else None
                except ValueError:
                    rs = None
                ic = " "
                if ci_ins is not None and ci_ins < len(toks):
                    v = toks[ci_ins]
                    ic = " " if v in (".", "?") else v
                key = (ch, rs, ic)
                if ch == chain and key in bfactors:
                    toks[ci_b] = f"{bfactors[key]:.2f}"
                elif ch != chain and not keep_others:
                    continue  # dropa a linha (--drop-other-chains)
                else:
                    toks[ci_b] = f"{missing:.2f}"
                fout.write(" ".join(_cif_quote(t) for t in toks) + "\n")
            else:
                fout.write(line)
                if not comment_written and line.lstrip().startswith("data_"):
                    fout.write(
                        f"#\n# B-FACTOR SUBSTITUIDO POR ESCORE DE "
                        f"{score_label.upper()} (msa2pdb.py)\n#\n")
                    comment_written = True


def _pdb_atom_line(record: str, serial: int, atom: str, alt: str, resname: str,
                   chain: str, resseq: int, icode: str, x: float, y: float,
                   z: float, occ: float, bf: float, element: str) -> str:
    """Monta uma linha ATOM/HETATM em colunas fixas do formato PDB."""
    if len(atom) >= 4 or len(element) >= 2:
        name = atom[:4].ljust(4)
    else:
        name = (" " + atom).ljust(4)
    alt = " " if alt in ("", ".", "?") else alt[:1]
    icode = " " if icode in ("", ".", "?") else icode[:1]
    ch = (chain or " ")[:1]
    return (f"{record:<6}{serial % 100000:>5} {name}{alt}{resname[:3]:>3} "
            f"{ch}{resseq:>4}{icode}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bf:6.2f}          "
            f"{element[:2]:>2}\n")


def write_pdb_from_cif(in_path: str, out_path: str, chain: str,
                       bfactors: Dict[Tuple[str, int, str], float],
                       missing: float, keep_others: bool,
                       score_label: str = "conservacao") -> None:
    """Converte um mmCIF em PDB, gravando o escore na coluna de B-factor.

    Emite todos os atomos do primeiro modelo (nao so os CA) para que o cartoon
    renderize. Limitado ao formato PDB: cadeias de 1 caractere e resseq <= 9999.
    """
    cols, rows = _read_cif_atom_site(in_path)
    c_rec = _cif_col(cols, "_atom_site.group_PDB")
    c_elem = _cif_col(cols, "_atom_site.type_symbol")
    c_atom = _cif_col(cols, "_atom_site.label_atom_id", "_atom_site.auth_atom_id")
    c_alt = _cif_col(cols, "_atom_site.label_alt_id")
    c_comp = _cif_col(cols, "_atom_site.label_comp_id", "_atom_site.auth_comp_id")
    c_ch = _cif_col(cols, "_atom_site.auth_asym_id", "_atom_site.label_asym_id")
    c_seq = _cif_col(cols, "_atom_site.auth_seq_id", "_atom_site.label_seq_id")
    c_ins = _cif_col(cols, "_atom_site.pdbx_PDB_ins_code")
    c_x = _cif_col(cols, "_atom_site.Cartn_x")
    c_y = _cif_col(cols, "_atom_site.Cartn_y")
    c_z = _cif_col(cols, "_atom_site.Cartn_z")
    c_occ = _cif_col(cols, "_atom_site.occupancy")
    c_model = _cif_col(cols, "_atom_site.pdbx_PDB_model_num")
    if None in (c_atom, c_comp, c_ch, c_seq, c_x, c_y, c_z):
        raise ValueError(
            f"o mmCIF {in_path} nao tem colunas _atom_site suficientes para "
            "converter em PDB")
    serial = 0
    first_model: Optional[str] = None
    with open(out_path, "w") as fout:
        fout.write(
            f"REMARK 500 B-FACTOR SUBSTITUIDO POR ESCORE DE "
            f"{score_label.upper()} (msa2pdb.py)\n")
        for r in rows:
            if c_model is not None and c_model < len(r):
                m = r[c_model]
                if first_model is None:
                    first_model = m
                elif m != first_model:
                    continue
            try:
                ch = r[c_ch]
                comp = r[c_comp].upper()
                rs = int(r[c_seq])
                x, y, z = float(r[c_x]), float(r[c_y]), float(r[c_z])
            except (IndexError, ValueError):
                continue
            icode = " "
            if c_ins is not None and c_ins < len(r):
                v = r[c_ins]
                icode = " " if v in (".", "?") else v
            key = (ch, rs, icode)
            if ch == chain and key in bfactors:
                bf = bfactors[key]
            elif ch != chain and not keep_others:
                continue
            else:
                bf = missing
            serial += 1
            record = "HETATM" if (c_rec is not None and c_rec < len(r)
                                  and r[c_rec] == "HETATM") else "ATOM"
            atom = r[c_atom] if c_atom < len(r) else ""
            alt = r[c_alt] if (c_alt is not None and c_alt < len(r)) else " "
            elem = r[c_elem] if (c_elem is not None and c_elem < len(r)) else ""
            occ = 1.0
            if c_occ is not None and c_occ < len(r):
                try:
                    occ = float(r[c_occ])
                except ValueError:
                    occ = 1.0
            fout.write(_pdb_atom_line(record, serial, atom, alt, comp, ch, rs,
                                      icode, x, y, z, occ, bf, elem))
        fout.write("END\n")


def write_structure(in_path: str, out_path: str, chain: str,
                    bfactors: Dict[Tuple[str, int, str], float],
                    missing: float, keep_others: bool,
                    score_label: str = "conservacao",
                    out_format: str = "pdb") -> None:
    """Grava a estrutura colorida. out_format 'pdb' (padrao) sempre gera PDB
    (convertendo se a entrada for mmCIF); 'same' mantem o formato de entrada."""
    in_fmt = detect_structure_format(in_path)
    out_fmt = in_fmt if out_format == "same" else "pdb"
    if out_fmt == "cif":
        write_cif(in_path, out_path, chain, bfactors, missing, keep_others,
                  score_label)
    elif in_fmt == "cif":
        write_pdb_from_cif(in_path, out_path, chain, bfactors, missing,
                           keep_others, score_label)
    else:
        write_pdb(in_path, out_path, chain, bfactors, missing, keep_others,
                  score_label)


def write_scores_table(path: str, rows: List[dict]) -> None:
    cols = ["msa_column", "chain", "resseq", "icode", "resname", "aa_struct",
            "aa_query", "score", "n_ungapped", "gap_fraction", "most_common_aa",
            "most_common_freq"]
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")


def _pymol_ramp_line(colors: Sequence[str], obj: str,
                     score_lo: float, score_hi: float,
                     bar_name: str = "conservation") -> str:
    """Comando ramp_new: barra de cor NATIVA do PyMOL.

    O ramp e uma legenda fixa na tela (rodape), que nao gira com a molecula.
    As ancoras da paleta sao distribuidas uniformemente entre o escore minimo
    e maximo mostrados; o PyMOL interpola as cores entre elas.
    """
    n = len(colors)
    if n == 1:
        levels = [score_lo, score_hi]
        rgbs = [colors[0], colors[0]]
    else:
        levels = [score_lo + (score_hi - score_lo) * i / (n - 1)
                  for i in range(n)]
        rgbs = list(colors)
    lv = "[" + ", ".join(f"{x:.3f}" for x in levels) + "]"
    cl = "[" + ", ".join("[%.4f, %.4f, %.4f]" % _hex_to_rgb01(c)
                         for c in rgbs) + "]"
    return f"ramp_new {bar_name}, {obj}, {lv}, {cl}"


def write_pymol_script(path: str, pdb_name: str, chain: str, missing: float,
                       metric: str, palette: str, b_lo: float, b_hi: float,
                       score_lo: float, score_hi: float,
                       scale_bar: bool, represent: str = "conservacao") -> None:
    obj = os.path.splitext(os.path.basename(pdb_name))[0]
    cutoff = missing + 0.01
    colors = resolve_palette(palette)
    names = [f"m2p{i}" for i in range(len(colors))]
    def_lines = []
    for n, c in zip(names, colors):
        r, g, b = _hex_to_rgb01(c)
        def_lines.append(f"set_color {n}, [{r:.4f}, {g:.4f}, {b:.4f}]")
    defs = "\n".join(def_lines)
    ramp = "_".join(names)  # spectrum aceita nomes de cor unidos por '_'
    pml_base = os.path.basename(path)
    pse_base = os.path.splitext(pml_base)[0] + ".pse"
    ramp_line = ""
    if scale_bar:
        # barra de cor nativa (ramp_new): legenda fixa na tela, nao gira.
        # ray_color_ramps=0 evita ray-tracear o gradiente no PyMOL oficial, mas
        # NAO remove os rotulos; para uma imagem sem a barra e preciso desligar
        # o objeto (gradiente + texto). O comando ray_nobar faz isso de uma vez.
        # a legenda do ramp e um overlay 2D composto na gravacao do PNG, nao no
        # buffer do ray; por isso ray_nobar salva o arquivo com o objeto ainda
        # desligado e so entao o reabilita (mantendo a barra na tela).
        ramp_line = (
            "# barra de cor nativa (legenda fixa na tela)\n"
            + _pymol_ramp_line(colors, obj, score_lo, score_hi, represent) + "\n"
            + "set ray_color_ramps, 0\n"
            + "python\n"
            + "from pymol import cmd as _c\n"
            + "def ray_nobar(filename, w=0, h=0):\n"
            + f"    _c.disable('{represent}')\n"
            + "    _c.ray(int(w), int(h))\n"
            + "    _c.png(filename, dpi=-1)\n"
            + f"    _c.enable('{represent}')\n"
            + "_c.extend('ray_nobar', ray_nobar)\n"
            + "python end\n"
            + "# imagem SEM a barra (gradiente + texto):  ray_nobar figura.png, 1200, 900\n"
            + f"# (ou manualmente:  disable {represent}; ray; png fig.png)\n")
    with open(path, "w") as fh:
        fh.write(f"""# Coloracao por {represent} ({metric}, paleta {palette}) - gerado por msa2pdb.py
load {os.path.basename(pdb_name)}, {obj}
hide everything
show cartoon, {obj}
color grey70, {obj}
# paleta '{palette}' (escore baixo -> alto)
{defs}
# residuos sem escore (nao mapeados no MSA) ficam em cinza
# faixa de cor esticada sobre os escores observados ({score_lo:.2f}-{score_hi:.2f})
spectrum b, {ramp}, {obj} and chain {chain} and b > {cutoff:.2f}, \
minimum={b_lo:.3f}, maximum={b_hi:.3f}
{ramp_line}set cartoon_transparency, 0.0
bg_color white
set ray_opaque_background, 0
# superficie opcional:
# show surface, {obj} and chain {chain}
# set transparency, 0.3
orient {obj} and chain {chain}
# para gravar a sessao:  pymol -cq {pml_base} -d "save {pse_base}"
""")


def write_chimerax_script(path: str, pdb_name: str, chain: str, missing: float,
                          metric: str, palette: str, b_lo: float, b_hi: float,
                          score_lo: float, score_hi: float,
                          scale_bar: bool, represent: str = "conservacao") -> None:
    cutoff = missing + 0.01
    colors = resolve_palette(palette)
    ramp = ":".join(colors)  # ChimeraX aceita hex unidos por ':'
    key_line = ""
    if scale_bar:
        # legenda nativa do ChimeraX (screen-space): rotulos so nos extremos
        swatches = [f"{colors[0]}:{score_lo:.2f}"]
        swatches += [f"{c}:" for c in colors[1:-1]]
        swatches.append(f"{colors[-1]}:{score_hi:.2f}")
        key_line = (f"key {' '.join(swatches)} pos 0.85,0.15 size 0.04,0.5 "
                    f"fontSize 14\n")
    with open(path, "w") as fh:
        fh.write(f"""# Coloracao por {represent} ({metric}, paleta {palette}) - gerado por msa2pdb.py
open {os.path.basename(pdb_name)}
hide atoms
show cartoon
color #b3b3b3
# faixa de cor esticada sobre os escores observados ({score_lo:.2f}-{score_hi:.2f})
color byattribute bfactor /{chain} & @@bfactor>{cutoff:.2f} \
palette {ramp} range {b_lo:.3f},{b_hi:.3f}
{key_line}set bgColor white
view
""")


def write_color_only_pymol_script(path: str, struct_name: str, chain: str,
                                  palette: str, color_range: str,
                                  bfactor_scale: float, scale_bar: bool) -> None:
    """Script .pml que colore a estrutura pela propria coluna de B-factor.

    Nao usa alinhamento: le os valores de B-factor no PyMOL em tempo de execucao
    e monta o spectrum + a barra de cor nativa (ramp_new). Com --color-range
    absolute a faixa e 0..bfactor_scale (ex.: pLDDT 0..100); com relative usa o
    min/max observado na cadeia.
    """
    obj = os.path.splitext(os.path.basename(struct_name))[0]
    colors = resolve_palette(palette)
    names = [f"m2p{i}" for i in range(len(colors))]
    set_colors = "\n".join(
        f"set_color {n}, [{r:.4f}, {g:.4f}, {b:.4f}]"
        for n, c in zip(names, colors) for (r, g, b) in (_hex_to_rgb01(c),))
    ramp = "_".join(names)
    cols_list = "[" + ", ".join("[%.4f, %.4f, %.4f]" % _hex_to_rgb01(c)
                                for c in colors) + "]"
    abs_line = (f"_lo, _hi = 0.0, {bfactor_scale:.3f}\n"
                if color_range == "absolute" else "")
    pml_base = os.path.basename(path)
    pse_base = os.path.splitext(pml_base)[0] + ".pse"

    bar_block = ""
    footer = ""
    if scale_bar:
        bar_block = (
            "cmd.set('ray_color_ramps', 0)\n"
            "_n = len(_cols)\n"
            "_levels = [_lo + (_hi - _lo) * _k / (_n - 1) for _k in range(_n)]\n"
            f"cmd.ramp_new('bfactor', '{obj}', _levels, _cols)\n"
            "def ray_nobar(filename, w=0, h=0):\n"
            "    cmd.disable('bfactor')\n"
            "    cmd.ray(int(w), int(h))\n"
            "    cmd.png(filename, dpi=-1)\n"
            "    cmd.enable('bfactor')\n"
            "cmd.extend('ray_nobar', ray_nobar)\n")
        footer = ("# barra de cor nativa (legenda fixa na tela)\n"
                  "# imagem SEM a barra:  ray_nobar figura.png, 1200, 900\n")

    # o load usa caminho absoluto para funcionar de qualquer diretorio (o .pml
    # nao copia a estrutura)
    struct_load = os.path.abspath(struct_name)
    header = (f"# Coloracao pela coluna de B-factor (paleta {palette}, faixa "
              f"{color_range}) - gerado por msa2pdb.py --color-only\n"
              f"load {struct_load}, {obj}\n"
              "hide everything\n"
              f"show cartoon, {obj}\n"
              f"color grey70, {obj}\n"
              f"# paleta '{palette}' (B-factor baixo -> alto)\n"
              f"{set_colors}\n")
    pyblock = (
        "python\n"
        "from pymol import cmd\n"
        f'_sel = "{obj} and chain {chain} and polymer"\n'
        f"_cols = {cols_list}\n"
        "_vals = []\n"
        'cmd.iterate(_sel, "_vals.append(b)", space={"_vals": _vals})\n'
        "if not _vals:\n"
        "    _vals = [0.0, 1.0]\n"
        "_lo, _hi = min(_vals), max(_vals)\n"
        f"{abs_line}"
        "if _hi <= _lo:\n"
        "    _hi = _lo + 1.0\n"
        f'cmd.spectrum("b", "{ramp}", _sel, minimum=_lo, maximum=_hi)\n'
        f"{bar_block}"
        "python end\n")
    tail = ("set cartoon_transparency, 0.0\n"
            "bg_color white\n"
            "set ray_opaque_background, 0\n"
            f"orient {obj} and chain {chain}\n"
            f"{footer}"
            f'# para gravar a sessao:  pymol -cq {pml_base} -d "save {pse_base}"\n')
    with open(path, "w") as fh:
        fh.write(header + pyblock + tail)


def render_pymol_session(pml_path: str, pse_path: str,
                         pymol_exe: str = "pymol") -> bool:
    """Executa o PyMOL headless para gravar a sessao .pse a partir do .pml.

    Reaproveita o proprio script .pml (mesma coloracao que o usuario veria
    interativamente) acrescentando um comando 'save'. Devolve True em sucesso.
    """
    import shutil
    import subprocess

    exe = shutil.which(pymol_exe)
    if exe is None:
        print(
            f"AVISO: '{pymol_exe}' nao encontrado no PATH; nao foi possivel gerar "
            f"{os.path.basename(pse_path)}. Gere manualmente com:\n"
            f"       {pymol_exe} -cq {os.path.basename(pml_path)} "
            f'-d "save {os.path.basename(pse_path)}"',
            file=sys.stderr,
        )
        return False

    workdir = os.path.dirname(os.path.abspath(pml_path)) or "."
    cmd = [exe, "-cq", os.path.basename(pml_path),
           "-d", f"save {os.path.basename(pse_path)}"]
    try:
        res = subprocess.run(cmd, cwd=workdir, capture_output=True,
                             text=True, timeout=300)
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"AVISO: falha ao executar o PyMOL: {exc}", file=sys.stderr)
        return False
    if not os.path.exists(pse_path):
        detail = (res.stderr or res.stdout or "").strip()
        print(f"AVISO: o PyMOL executou mas {os.path.basename(pse_path)} nao foi "
              f"criado.\n{detail}", file=sys.stderr)
        return False
    return True


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Projeta variacao/conservacao de um MSA no B-factor de uma "
                    "estrutura PDB/mmCIF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-m", "--msa", default=None,
                   help="alinhamento em FASTA, Clustal ou Stockholm "
                        "(obrigatorio, exceto com --color-only)")
    p.add_argument("-s", "--structure", required=True,
                   help="arquivo de estrutura de entrada (PDB ou mmCIF/.cif)")
    p.add_argument("-c", "--chain", default=None,
                   help="cadeia a colorir (padrao: primeira cadeia com proteina)")
    p.add_argument("-o", "--output-prefix", default=None,
                   help="prefixo dos arquivos de saida (padrao: "
                        "'msa2pdb-conservation', ou 'msa2pdb-color-only' com "
                        "--color-only)")
    p.add_argument("--color-only", action="store_true",
                   help="nao usa alinhamento: gera apenas um .pml que colore a "
                        "estrutura pela propria coluna de B-factor com a paleta "
                        "escolhida (ex.: pLDDT com --palette plddt --color-range "
                        "absolute)")
    p.add_argument("--metric", choices=sorted(METRICS), default="jsd",
                   help="metrica de conservacao")
    p.add_argument("--represent", choices=["variation", "conservation"],
                   default="variation",
                   help="quantidade projetada no B-factor e nas cores: 'variation' "
                        "(padrao; posicoes variaveis recebem valores altos) ou "
                        "'conservation' (o inverso). As metricas medem conservacao; "
                        "'variation' usa 1 - conservacao")
    p.add_argument("--weighting", choices=["henikoff", "cluster", "none"],
                   default="henikoff", help="ponderacao de sequencias")
    p.add_argument("--weight-threshold", type=float, default=0.8,
                   help="identidade para agrupar em --weighting cluster")
    p.add_argument("--max-identity", type=float, default=None,
                   help="remove sequencias acima desta identidade com uma ja aceita "
                        "(ex.: 0.9); desativado por padrao")
    p.add_argument("--seq-id", default=None,
                   help="nome da sequencia do MSA correspondente a estrutura")
    p.add_argument("--seq-index", type=int, default=None,
                   help="indice (1-based) da sequencia do MSA correspondente")
    p.add_argument("--min-occupancy", type=float, default=0.1,
                   help="fracao minima de sequencias sem gap para pontuar a coluna")
    p.add_argument("--no-gap-penalty", action="store_true",
                   help="nao multiplicar o escore por (1 - fracao de gaps)")
    p.add_argument("--bfactor-scale", type=float, default=100.0,
                   help="fator aplicado ao escore [0,1] antes de gravar no B-factor")
    p.add_argument("--missing", type=float, default=-1.0,
                   help="valor de B-factor para residuos sem escore")
    p.add_argument("--drop-other-chains", action="store_true",
                   help="remove as demais cadeias do PDB de saida")
    p.add_argument("--min-map-identity", type=float, default=0.7,
                   help="identidade minima estrutura/sequencia para aceitar o mapeamento")
    p.add_argument("--palette", default="conservation", metavar="NOME",
                   help="escala de cores dos scripts de visualizacao; sequenciais "
                        "(viridis, magma, plasma, inferno, cividis, turbo, rocket, "
                        "mako, flare, crest) ou divergentes (coolwarm, rdbu, spectral, "
                        "vlag, icefire), alem de 'plddt' (AlphaFold); sufixo _r "
                        "inverte (ex.: viridis_r)")
    p.add_argument("--pse", action="store_true",
                   help="executa o PyMOL headless para gerar tambem a sessao .pse")
    p.add_argument("--pymol", default="pymol", metavar="EXE",
                   help="executavel do PyMOL usado por --pse")
    p.add_argument("--color-range", choices=["relative", "absolute"],
                   default="relative",
                   help="'relative' estica a escala de cor sobre os escores "
                        "observados (realca a variacao); 'absolute' usa a faixa "
                        "fixa 0..1 (comparavel entre proteinas). Nao altera os "
                        "valores gravados no B-factor, apenas a coloracao")
    p.add_argument("--no-scale-bar", action="store_true",
                   help="nao desenha a barra de escala de cores nos scripts")
    p.add_argument("--out-format", choices=["pdb", "same"], default="pdb",
                   help="formato da estrutura de saida: 'pdb' (padrao; converte "
                        "mmCIF em PDB) ou 'same' (mantem o formato de entrada)")
    return p


def run_color_only(args) -> int:
    """Gera apenas o .pml que colore a estrutura pela coluna de B-factor."""
    chain = args.chain
    if chain is None:
        for ch in structure_chains(args.structure):
            if read_structure_residues(args.structure, ch):
                chain = ch
                break
        if chain is None:
            print("erro: nenhuma cadeia com residuos proteicos encontrada",
                  file=sys.stderr)
            return 1
        print(f"cadeia nao informada; usando '{chain}'")

    residues = read_structure_residues(args.structure, chain)
    if not residues:
        print(f"erro: cadeia '{chain}' nao contem residuos proteicos em "
              f"{args.structure}; cadeias disponiveis: "
              f"{structure_chains(args.structure)}", file=sys.stderr)
        return 1
    print(f"--color-only: {len(residues)} residuos na cadeia {chain} de "
          f"{args.structure}")
    print(f"coloracao pela coluna de B-factor (paleta {args.palette}, faixa "
          f"{args.color_range})")

    pml_out = f"{args.output_prefix}.pml"
    write_color_only_pymol_script(pml_out, args.structure, chain, args.palette,
                                  args.color_range, args.bfactor_scale,
                                  not args.no_scale_bar)
    outputs = [pml_out]
    if args.pse:
        pse_out = f"{args.output_prefix}.pse"
        if render_pymol_session(pml_out, pse_out, args.pymol):
            outputs.append(pse_out)
    print("\nescrito: " + "\n         ".join(outputs))
    print(f"\nabra com:  pymol {pml_out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    resolve_palette(args.palette)  # valida cedo, antes do calculo pesado

    if args.output_prefix is None:
        args.output_prefix = ("msa2pdb-color-only" if args.color_only
                              else "msa2pdb-conservation")

    if args.color_only:
        return run_color_only(args)

    if not args.msa:
        print("erro: -m/--msa e obrigatorio (exceto com --color-only)",
              file=sys.stderr)
        return 1

    names, seqs = read_alignment(args.msa)
    mat = encode_alignment(seqs)
    n_seqs, n_cols = mat.shape
    print(f"MSA: {n_seqs} sequencias x {n_cols} colunas ({args.msa})")

    chain = args.chain
    if chain is None:
        for ch in structure_chains(args.structure):
            if read_structure_residues(args.structure, ch):
                chain = ch
                break
        if chain is None:
            print("erro: nenhuma cadeia com residuos proteicos encontrada",
                  file=sys.stderr)
            return 1
        print(f"cadeia nao informada; usando '{chain}'")

    residues = read_structure_residues(args.structure, chain)
    if not residues:
        print(f"erro: cadeia '{chain}' nao contem residuos proteicos em "
              f"{args.structure}; cadeias disponiveis: "
              f"{structure_chains(args.structure)}", file=sys.stderr)
        return 1
    struct_seq = "".join(r.aa for r in residues)
    print(f"estrutura: cadeia {chain}, {len(residues)} residuos")

    # --- filtro de redundancia opcional -----------------------------------
    kept = list(range(n_seqs))
    if args.max_identity is not None:
        reps, _ = greedy_cluster(mat, args.max_identity)
        kept = reps
        print(f"filtro de redundancia a {args.max_identity:.0%}: "
              f"{len(kept)}/{n_seqs} sequencias mantidas")

    q_global = pick_query_sequence(names, seqs, mat, struct_seq,
                                   args.seq_id, args.seq_index)
    if q_global not in kept:  # a sequencia da estrutura nunca e descartada
        kept.append(q_global)
        kept.sort()
    sub_mat = mat[kept]
    print(f"sequencia de referencia: '{names[q_global]}' (indice {q_global + 1})")

    # --- diagnosticos de diversidade --------------------------------------
    mpi = mean_pairwise_identity(sub_mat)
    reps80, labels80 = greedy_cluster(sub_mat, 0.8)
    neff = len(reps80)
    print(f"identidade media par-a-par: {mpi:.1%}")
    print(f"Neff (clusters a 80% de identidade): {neff}")

    warnings: List[str] = []
    if sub_mat.shape[0] < 10:
        warnings.append(f"apenas {sub_mat.shape[0]} sequencias; o minimo pratico "
                        "recomendado e ~10, e 50-100 e o desejavel")
    if neff < 10:
        warnings.append(f"Neff = {neff}: o alinhamento tem pouquissima diversidade "
                        "efetiva; os escores tendem a saturar em 1.0 e nao "
                        "distinguem restricao funcional de simples ausencia de "
                        "tempo evolutivo")
    if mpi > 0.9:
        warnings.append(f"identidade media de {mpi:.1%}: sequencias quase identicas "
                        "carregam pouca informacao sobre conservacao")
    for w in warnings:
        print(f"AVISO: {w}", file=sys.stderr)

    # --- pesos e escores ---------------------------------------------------
    if args.weighting == "henikoff":
        weights = henikoff_weights(sub_mat)
    elif args.weighting == "cluster":
        weights = cluster_weights(sub_mat, args.weight_threshold)
    else:
        weights = np.full(sub_mat.shape[0], 1.0 / sub_mat.shape[0])

    freqs, gap_frac = column_frequencies(sub_mat, weights)
    conservation = METRICS[args.metric](freqs)  # sempre em [0,1], alto=conservado
    # 'variation' inverte antes da penalidade de gap, para que colunas com muitos
    # gaps sejam atenuadas em direcao a zero (baixo sinal) em ambos os modos
    scores = 1.0 - conservation if args.represent == "variation" else conservation
    if not args.no_gap_penalty:
        scores = scores * (1.0 - gap_frac)
    occupancy = 1.0 - gap_frac
    scores = np.where(occupancy >= args.min_occupancy, scores, np.nan)

    n_ungapped = (sub_mat >= 0).sum(axis=0)
    most_common = freqs.argmax(axis=1)
    most_common_freq = freqs.max(axis=1)

    # --- mapeamento --------------------------------------------------------
    mapping, map_id = map_structure_to_columns(struct_seq, seqs[q_global])
    print(f"mapeamento estrutura->MSA: {len(mapping)}/{len(residues)} residuos, "
          f"identidade {map_id:.1%}")
    if map_id < args.min_map_identity:
        print(f"erro: identidade do mapeamento ({map_id:.1%}) abaixo de "
              f"--min-map-identity ({args.min_map_identity:.1%}). A sequencia "
              "escolhida provavelmente nao corresponde a esta cadeia; use "
              "--seq-id ou --seq-index.", file=sys.stderr)
        return 1

    bfactors: Dict[Tuple[str, int, str], float] = {}
    rows: List[dict] = []
    n_scored = 0
    for i, res in enumerate(residues):
        col = mapping.get(i)
        score = float("nan") if col is None else float(scores[col])
        if col is not None and not math.isnan(score):
            bfactors[res.key] = score * args.bfactor_scale
            n_scored += 1
        rows.append({
            "msa_column": "" if col is None else col + 1,
            "chain": res.chain,
            "resseq": res.resseq,
            "icode": res.icode.strip(),
            "resname": res.resname,
            "aa_struct": res.aa,
            "aa_query": "" if col is None else seqs[q_global][col],
            "score": "NA" if math.isnan(score) else f"{score:.4f}",
            "n_ungapped": "" if col is None else int(n_ungapped[col]),
            "gap_fraction": "" if col is None else f"{gap_frac[col]:.3f}",
            "most_common_aa": "" if col is None else AA[most_common[col]],
            "most_common_freq": "" if col is None else f"{most_common_freq[col]:.3f}",
        })

    repr_pt = "variacao" if args.represent == "variation" else "conservacao"
    valid = np.array([float(r["score"]) for r in rows if r["score"] != "NA"])
    # residuos invariantes = coluna com um unico tipo de residuo (freq do
    # dominante == 1). Deriva da composicao, nao do escore: 'jsd'/'blosum' nao
    # levam a conservacao a 1.0, entao contar pelo escore subestimaria (ou daria
    # zero). most_common_freq e a fracao ponderada do aminoacido dominante.
    n_inv = sum(1 for r in rows
                if r["score"] != "NA" and r["most_common_freq"] != ""
                and float(r["most_common_freq"]) >= 0.999)
    print(f"residuos pontuados: {n_scored}/{len(residues)}")
    if valid.size:
        print(f"{repr_pt} ({args.metric}): min {valid.min():.3f}  "
              f"mediana {np.median(valid):.3f}  max {valid.max():.3f}  "
              f"residuos invariantes: {n_inv}")

    # --- saidas ------------------------------------------------------------
    in_fmt = detect_structure_format(args.structure)
    out_fmt = in_fmt if args.out_format == "same" else "pdb"
    struct_ext = ".cif" if out_fmt == "cif" else ".pdb"
    struct_out = f"{args.output_prefix}{struct_ext}"
    tsv_out = f"{args.output_prefix}_scores.tsv"
    pml_out = f"{args.output_prefix}.pml"
    cxc_out = f"{args.output_prefix}.cxc"
    # --- faixa de cor da visualizacao -------------------------------------
    # o B-factor gravado e sempre o escore absoluto (comparavel entre
    # proteinas); aqui decidimos apenas sobre que intervalo o gradiente de cor
    # e esticado. 'relative' usa o min/max observado e realca a variacao.
    bvals = np.array(list(bfactors.values()), dtype=float)
    if (args.color_range == "relative" and bvals.size >= 2
            and bvals.max() > bvals.min()):
        b_lo, b_hi = float(bvals.min()), float(bvals.max())
    else:
        b_lo, b_hi = 0.0, float(args.bfactor_scale)
    scale = args.bfactor_scale if args.bfactor_scale else 1.0
    score_lo, score_hi = b_lo / scale, b_hi / scale
    if args.color_range == "relative" and bvals.size >= 2:
        print(f"coloracao relativa: escala esticada de {score_lo:.2f} a "
              f"{score_hi:.2f} (min/max observados)")
    scale_bar = not args.no_scale_bar

    write_structure(args.structure, struct_out, chain, bfactors, args.missing,
                    not args.drop_other_chains, repr_pt, args.out_format)
    write_scores_table(tsv_out, rows)
    write_pymol_script(pml_out, struct_out, chain, args.missing, args.metric,
                       args.palette, b_lo, b_hi, score_lo, score_hi, scale_bar,
                       repr_pt)
    write_chimerax_script(cxc_out, struct_out, chain, args.missing, args.metric,
                          args.palette, b_lo, b_hi, score_lo, score_hi, scale_bar,
                          repr_pt)
    outputs = [struct_out, tsv_out, pml_out, cxc_out]

    if args.pse:
        pse_out = f"{args.output_prefix}.pse"
        if render_pymol_session(pml_out, pse_out, args.pymol):
            outputs.append(pse_out)

    print("\nescrito: " + "\n         ".join(outputs))
    print(f"\nabra com:  pymol {pml_out}    ou    chimerax {cxc_out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        sys.exit(1)
