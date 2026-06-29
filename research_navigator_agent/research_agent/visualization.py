from __future__ import annotations

import tempfile
from typing import Optional

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyvis.network import Network

from .models import Paper
from .processing import keyword_heatmap_df, method_evolution_df, publication_count_df, sankey_data


def publication_timeline_figure(papers: list[Paper]) -> go.Figure:
    df = publication_count_df(papers)
    if df.empty:
        return go.Figure()
    fig = px.bar(df, x="year", y="count", title="연도별 관련 논문 수")
    fig.update_layout(xaxis_title="연도", yaxis_title="논문 수", height=430)
    return fig


def method_evolution_figure(papers: list[Paper]) -> go.Figure:
    df = method_evolution_df(papers)
    if df.empty:
        return go.Figure()
    fig = px.area(df, x="year", y="count", color="method_family", title="방법론 변화 추정")
    fig.update_layout(xaxis_title="연도", yaxis_title="논문 수", height=470, legend_title="방법론")
    return fig


def keyword_heatmap_figure(papers: list[Paper]) -> go.Figure:
    df = keyword_heatmap_df(papers, top_n=14)
    if df.empty:
        return go.Figure()
    pivot = df.pivot_table(index="keyword", columns="year", values="count", aggfunc="sum", fill_value=0)
    fig = px.imshow(pivot, aspect="auto", title="핵심 키워드 연도별 등장 빈도")
    fig.update_layout(xaxis_title="연도", yaxis_title="키워드", height=520)
    return fig


def sankey_figure(papers: list[Paper]) -> go.Figure:
    labels, sources, targets, values = sankey_data(papers)
    if not labels or not sources:
        return go.Figure()
    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(label=labels, pad=15, thickness=16),
                link=dict(source=sources, target=targets, value=values),
            )
        ]
    )
    fig.update_layout(title_text="방법론 흐름 Sankey Diagram: Early → Middle → Recent", height=520)
    return fig


def pyvis_graph_html(G: nx.Graph, height: str = "680px") -> str:
    net = Network(height=height, width="100%", bgcolor="#111318", font_color="#f2f2f2", notebook=False, cdn_resources="remote")
    for node, data in G.nodes(data=True):
        net.add_node(
            node,
            label=data.get("label", node),
            title=data.get("title", ""),
            color=data.get("color", None),
            size=data.get("size", 12),
        )
    for source, target, data in G.edges(data=True):
        relation = data.get("relation", "")
        dashes = relation == "semantic_similarity"
        net.add_edge(
            source,
            target,
            value=data.get("weight", 1),
            title=data.get("title", relation),
            label="" if relation != "semantic_similarity" else "sim",
            dashes=dashes,
        )
    net.repulsion(node_distance=150, central_gravity=0.15, spring_length=180, spring_strength=0.05, damping=0.09)
    net.set_options(
        """
        var options = {
          "interaction": {"hover": true, "navigationButtons": true, "keyboard": true},
          "nodes": {"font": {"size": 15}},
          "edges": {"smooth": {"type": "dynamic"}, "font": {"size": 8}},
          "physics": {"stabilization": {"iterations": 120}}
        }
        """
    )
    # pyvis returns a full HTML document as a string.
    return net.generate_html(notebook=False)
