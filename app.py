import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from collections import Counter
import tempfile
import os

# Extract keywords from reviews
def extract_keywords(review):
    words = review.lower().split()
    keywords = [word.strip('.,!?"\'') for word in words if word not in ENGLISH_STOP_WORDS and len(word) > 2]
    return keywords

# Build graph from DataFrame
def build_graph(df):
    G = nx.Graph()

    for _, row in df.iterrows():
        user = f"user:{row['user']}"
        product = f"product:{row['product']}"
        review = row['review']
        keywords = extract_keywords(review)

        G.add_node(user, label=row['user'], type='user')
        G.add_node(product, label=row['product'], type='product')
        G.add_edge(user, product, relation="reviewed")

        for keyword in keywords:
            keyword_node = f"keyword:{keyword}"
            G.add_node(keyword_node, label=keyword, type='keyword')
            G.add_edge(user, keyword_node, relation="mentions")
            G.add_edge(product, keyword_node, relation="associated_with")

    return G

# Render the graph and return path to HTML
def display_graph(G):
    net = Network(height="600px", width="100%", notebook=False, cdn_resources="in_line")

    for node, attrs in G.nodes(data=True):
        color = {"user": "skyblue", "product": "orange", "keyword": "lightgreen"}[attrs["type"]]
        net.add_node(node, label=attrs["label"], color=color)

    for source, target, edge in G.edges(data=True):
        net.add_edge(source, target, title=edge.get('relation', ''))

    html_path = "graph.html"
    net_html = net.generate_html()  # get the HTML as a string

    # Explicitly write using utf-8 encoding
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(net_html)

    return html_path



# Streamlit App
st.set_page_config(page_title="Review Graph Analyzer", layout="wide")
st.title("📦 Review Graph Analyzer")

uploaded_file = st.file_uploader("Upload CSV file with columns: user, product, review", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if {'user', 'product', 'review'}.issubset(df.columns):
        G = build_graph(df)
        html_path = display_graph(G)

        st.success("✅ Graph built successfully!")
        st.components.v1.html(open(html_path, 'r', encoding='utf-8').read(), height=600)

        # ---- Summary Section ----
        st.subheader("📊 Dataset Summary")
        user_count = sum(1 for n in G.nodes if G.nodes[n]['type'] == 'user')
        product_count = sum(1 for n in G.nodes if G.nodes[n]['type'] == 'product')
        keyword_count = sum(1 for n in G.nodes if G.nodes[n]['type'] == 'keyword')
        st.markdown(f"- **Total Users**: {user_count}")
        st.markdown(f"- **Total Products**: {product_count}")
        st.markdown(f"- **Total Keywords**: {keyword_count}")
        st.markdown(f"- **Total Reviews**: {df.shape[0]}")

        # ---- Top Keywords ----
        st.subheader("🔥 Top 5 Keywords (by connections)")
        centrality = nx.degree_centrality(G)
        keywords_only = {n: c for n, c in centrality.items() if G.nodes[n]['type'] == 'keyword'}
        top_keywords = sorted(keywords_only.items(), key=lambda x: x[1], reverse=True)[:5]
        for kw, score in top_keywords:
            st.markdown(f"- {G.nodes[kw]['label']} (score: {score:.3f})")

        # ---- Top Influential Users ----
        st.subheader("🌟 Top 3 Influential Users (PageRank)")
        pagerank = nx.pagerank(G)
        users_only = {n: pr for n, pr in pagerank.items() if G.nodes[n]['type'] == 'user'}
        top_users = sorted(users_only.items(), key=lambda x: x[1], reverse=True)[:3]
        for usr, score in top_users:
            st.markdown(f"- {G.nodes[usr]['label']} (PageRank: {score:.4f})")
        
        st.subheader("🧠 Top 5 Bridge Nodes (Betweenness Centrality)")
        betweenness = nx.betweenness_centrality(G, normalized=True)
        top_betweenness = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5]
        for node, score in top_betweenness:
            node_type = G.nodes[node]['type']
            node_label = G.nodes[node]['label']
            st.markdown(f"- {node_label} ({node_type}, score: {score:.4f})")

    else:
        st.error("❌ CSV must contain 'user', 'product', and 'review' columns.")