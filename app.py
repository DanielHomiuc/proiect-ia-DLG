"""
app.py - Streamlit GUI for TSP + NLP Lab 12.

Run:
    pip install streamlit
    streamlit run app.py

Place this file in the root of proiect_ia/ (same level as tsp/ and nlp/).
"""

import sys
import os
import io
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
TSP_SRC  = os.path.join(ROOT, 'tsp', 'src')
NLP_SRC  = os.path.join(ROOT, 'nlp', 'src')
NLP_DATA = os.path.join(ROOT, 'nlp', 'data')

if TSP_SRC not in sys.path:
    sys.path.insert(0, TSP_SRC)
if NLP_SRC not in sys.path:
    sys.path.insert(0, NLP_SRC)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Algorithm Explorer",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 AI Algorithm Explorer")
st.caption("TSP Optimization & NLP Classification ")

tab_tsp, tab_nlp, tab_about = st.tabs(["📍 TSP Algorithms", "📝 NLP Classification", "👥 About Team"])


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def fig_to_st(fig):
    """Render a matplotlib figure into Streamlit."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════════════════
#  TSP TAB
# ══════════════════════════════════════════════════════════════════════════════

with tab_tsp:
    st.header("Travelling Salesman Problem")
    st.markdown(
        "Compare **BKT · NN · HC · SA · GA** on the same random instance. "
        "Adjust parameters in the sidebar, then press **Run**."
    )

    # ── Sidebar-like controls inside the tab ─────────────────────────────────
    col_params, col_results = st.columns([1, 2])

    with col_params:
        st.subheader("⚙️ Parameters")
        n_cities  = st.slider("Number of cities (N)", 5, 20, 12)
        seed      = st.number_input("Random seed", 0, 9999, 42, step=1)

        st.markdown("**BKT mode**")
        bkt_mode  = st.selectbox("Stop mode", ["toate", "prima", "timp", "y_solutii"])
        bkt_time  = st.number_input("BKT time limit (s)", 1, 60, 10, step=1)
        bkt_y     = st.number_input("BKT y_solutii", 1, 1000, 10, step=1)

        st.markdown("**SA parameters**")
        sa_tmax   = st.number_input("T_max", 100, 50000, 5000, step=500)
        sa_tmin   = st.number_input("T_min", 0.01, 10.0, 0.1, step=0.1)
        sa_alpha  = st.slider("Alpha (cooling)", 0.90, 0.999, 0.995, step=0.001, format="%.3f")

        st.markdown("**GA parameters**")
        ga_pop    = st.slider("Population size", 10, 300, 100, step=10)
        ga_gen    = st.slider("Generations", 100, 1000, 300, step=50)
        ga_mut    = st.slider("Mutation %", 1, 99, 50)

        st.markdown("**Matrix I/O**")
        uploaded_matrix = st.file_uploader("📂 Load Matrix (.txt)", type=["txt"])

        run_tsp = st.button("▶ Run TSP", type="primary", use_container_width=True)

    with col_results:
        # ── Load matrix from file if uploaded ────────────────────────────────
        loaded_matrix = None
        loaded_n = None
        if uploaded_matrix is not None:
            try:
                content = uploaded_matrix.read().decode('utf-8').strip().splitlines()
                loaded_n = int(content[0])
                loaded_matrix = [[int(x) for x in content[i+1].split()] for i in range(loaded_n)]
                st.success(f"✅ Matrix loaded: N={loaded_n}")
            except Exception as e:
                st.error(f"Error loading matrix: {e}")

        if run_tsp:
            try:
                from io_utils import genereaza_matrice_aleatorie
                from backtracking import rezolva_tsp_backtracking
                from nearest_neighbor import rezolva_tsp_nn_multistart
                from hill_climbing import rezolva_tsp_hc
                from simulated_annealing import SimulatedAnnealing
                from genetic_algorithm import rezolva_tsp_ga
                from visualization import (
                    plot_comparison_bar, plot_convergence_sa,
                    plot_acceptance_probability, plot_ga_convergence,
                    plot_heatmap_distance,
                )
            except ImportError as e:
                st.error(f"Import error: {e}")
                st.stop()

            if loaded_matrix is not None:
                matrice = loaded_matrix
                n_cities = loaded_n
                st.info(f"Using loaded matrix (N={n_cities})")
            else:
                matrice = genereaza_matrice_aleatorie(n_cities, seed=int(seed))

            labels, costs, times_list = [], [], []

            progress = st.progress(0, text="Running algorithms...")

            # BKT
            progress.progress(10, "BKT — Backtracking...")
            t0 = time.perf_counter()
            tr_bkt, c_bkt, nr_sol, t_bkt = rezolva_tsp_backtracking(
                n_cities, matrice, mod=bkt_mode,
                timp_max=float(bkt_time), y_max=int(bkt_y)
            )
            labels.append('BKT'); costs.append(c_bkt); times_list.append(t_bkt)

            # NN
            progress.progress(30, "NN — Nearest Neighbour...")
            t0 = time.perf_counter()
            tr_nn, c_nn, _ = rezolva_tsp_nn_multistart(n_cities, matrice)
            t_nn = time.perf_counter() - t0
            labels.append('NN'); costs.append(c_nn); times_list.append(t_nn)

            # HC
            progress.progress(50, "HC — Hill Climbing...")
            t0 = time.perf_counter()
            tr_hc, c_hc = rezolva_tsp_hc(n_cities, matrice, reporniri=15)
            t_hc = time.perf_counter() - t0
            labels.append('HC'); costs.append(c_hc); times_list.append(t_hc)

            # SA
            progress.progress(65, "SA — Simulated Annealing...")
            sa = SimulatedAnnealing(
                matrice, T_max=float(sa_tmax),
                T_min=float(sa_tmin), alpha=float(sa_alpha),
                iterations_per_temp=100,
            )
            t0 = time.perf_counter()
            tr_sa, c_sa = sa.solve(start_with_nn=True)
            t_sa = time.perf_counter() - t0
            labels.append('SA'); costs.append(c_sa); times_list.append(t_sa)

            # GA
            progress.progress(80, "GA — Genetic Algorithm...")
            tr_ga, c_ga, t_ga, ga_inst = rezolva_tsp_ga(
                n_cities, matrice,
                pop_size=int(ga_pop), n_generatii=int(ga_gen),
                rata_mutatie=int(ga_mut), verbose=False,
            )
            labels.append('GA'); costs.append(c_ga); times_list.append(t_ga)

            progress.progress(100, "Done!")

            # ── Results table ─────────────────────────────────────────────────
            st.subheader("📊 Results")
            import pandas as pd
            df = pd.DataFrame({
                'Algorithm': labels,
                'Best Cost': [f"{c:.1f}" for c in costs],
                'Time (s)':  [f"{t:.3f}" for t in times_list],
            })
            st.dataframe(df, use_container_width=True, hide_index=True)

            best_idx = costs.index(min(costs))
            st.success(f"🏆 Best: **{labels[best_idx]}** with cost **{costs[best_idx]:.1f}**")

            # Save matrix — always available after Run
            lines = [str(n_cities)]
            for row in matrice:
                lines.append(" ".join(str(x) for x in row))
            matrix_str = "\n".join(lines)
            st.download_button(
                label="💾 Download Matrix File",
                data=matrix_str,
                file_name=f"matrix_N{n_cities}_seed{seed}.txt",
                mime="text/plain",
            )

            # ── Plots ──────────────────────────────────────────────────────────
            st.subheader("📈 Charts")

            # Comparison bar
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
            bars1 = ax1.bar(labels, costs, color=colors, edgecolor='black', alpha=0.85)
            ax1.set_ylabel("Best tour cost"); ax1.set_title("Solution Quality")
            for bar, val in zip(bars1, costs):
                ax1.text(bar.get_x() + bar.get_width()/2, val*1.01, f"{val:.1f}",
                         ha='center', va='bottom', fontsize=9)
            bars2 = ax2.bar(labels, times_list, color=colors, edgecolor='black', alpha=0.85)
            ax2.set_ylabel("Time (s)"); ax2.set_title("Runtime")
            for bar, val in zip(bars2, times_list):
                ax2.text(bar.get_x() + bar.get_width()/2, val*1.01, f"{val:.3f}s",
                         ha='center', va='bottom', fontsize=9)
            plt.suptitle(f"TSP Algorithm Comparison (N={n_cities})", fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.image(fig_to_st(fig))

            c1, c2 = st.columns(2)

            # Heatmap
            with c1:
                fig2, ax = plt.subplots(figsize=(5, 4))
                import seaborn as sns
                sns.heatmap(matrice, annot=(n_cities <= 12), fmt='.0f',
                            cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Distance'})
                ax.set_title(f"Distance Matrix (N={n_cities})")
                plt.tight_layout()
                st.image(fig_to_st(fig2))

            # SA convergence
            with c2:
                fig3, (ax3, ax4) = plt.subplots(1, 2, figsize=(10, 4))
                ax3.plot(sa.cost_history, alpha=0.5, linewidth=1, color='steelblue', label='Current')
                ax3.plot(sa.best_history, linewidth=2, color='tomato', label='Best')
                ax3.set_xlabel("Temperature step"); ax3.set_ylabel("Tour cost")
                ax3.set_title("SA - Cost Convergence"); ax3.legend(); ax3.grid(True, alpha=0.3)
                ax4.semilogy(sa.temp_history, color='darkorange', linewidth=1.5)
                ax4.set_xlabel("Temperature step"); ax4.set_ylabel("Temperature (log)")
                ax4.set_title("SA - Cooling Schedule"); ax4.grid(True, alpha=0.3)
                plt.tight_layout()
                st.image(fig_to_st(fig3))

            # GA convergence
            distante = [-f for f in ga_inst.best_solutions_fitness]
            fig4, ax5 = plt.subplots(figsize=(8, 4))
            ax5.plot(distante, color='steelblue', linewidth=1.5)
            ax5.set_xlabel("Generation"); ax5.set_ylabel("Best tour cost")
            ax5.set_title(f"GA Convergence (pop={ga_pop}, mut={ga_mut}%)")
            ax5.grid(True, alpha=0.3)
            plt.tight_layout()
            st.image(fig_to_st(fig4))

            # SA acceptance probability
            delta_e = np.linspace(0, 500, 300)
            temps = [5000, 1000, 200, 50, 10]
            fig5, ax6 = plt.subplots(figsize=(8, 4))
            colors2 = plt.cm.plasma(np.linspace(0.1, 0.9, len(temps)))
            for T, color in zip(temps, colors2):
                ax6.plot(delta_e, np.exp(-delta_e / T), linewidth=2, color=color, label=f"T={T}")
            ax6.set_xlabel("Deterioration ΔE"); ax6.set_ylabel("Acceptance probability P")
            ax6.set_title("Metropolis criterion: P = exp(−ΔE / T)")
            ax6.legend(); ax6.grid(True, alpha=0.3)
            plt.tight_layout()
            st.image(fig_to_st(fig5))

        else:
            st.info("👈 Set parameters and press **Run TSP** to start.")


# ══════════════════════════════════════════════════════════════════════════════
#  NLP TAB
# ══════════════════════════════════════════════════════════════════════════════

with tab_nlp:
    st.header("NLP Text Classification")
    st.markdown(
        "Train and compare **Naive Bayes · LinearSVC · Logistic Regression · Random Forest** "
        "on real English datasets using TF-IDF."
    )

    col_nlp_params, col_nlp_results = st.columns([1, 2])

    with col_nlp_params:
        st.subheader("⚙️ Parameters")

        dataset_choice = st.selectbox(
            "Dataset",
            ["SMS Spam Collection", "AG News (4 classes)", "IMDb Sentiment"],
            index=0,
        )
        dataset_map = {
            "SMS Spam Collection":  "sms",
            "AG News (4 classes)":  "agnews",
            "IMDb Sentiment":       "imdb",
        }

        ngram_min = st.selectbox("N-gram min", [1, 2], index=0)
        ngram_max = st.selectbox("N-gram max", [1, 2, 3], index=0)
        if ngram_max < ngram_min:
            ngram_max = ngram_min

        max_feat_opt = st.selectbox(
            "Max features", ["500", "1000", "5000", "10000", "All"], index=3
        )
        max_features = None if max_feat_opt == "All" else int(max_feat_opt)

        run_nlp = st.button("▶ Run NLP", type="primary", use_container_width=True)

    with col_nlp_results:
        if run_nlp:
            try:
                import csv, random as rnd
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.linear_model import LogisticRegression
                from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
                from sklearn.model_selection import train_test_split
                from sklearn.naive_bayes import MultinomialNB
                from sklearn.pipeline import Pipeline
                from sklearn.svm import LinearSVC
                from sklearn.ensemble import RandomForestClassifier
                import pandas as pd
            except ImportError as e:
                st.error(f"Import error: {e}")
                st.stop()

            dataset_key = dataset_map[dataset_choice]

            # ── Load dataset ──────────────────────────────────────────────────
            progress_nlp = st.progress(0, "Loading dataset...")

            texts, labels, class_names = [], [], []

            if dataset_key == 'sms':
                path = os.path.join(NLP_DATA, 'SMSSpamCollection')
                if not os.path.exists(path):
                    st.error(f"File not found: {path}")
                    st.stop()
                with open(path, encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line: continue
                        parts = line.split('\t', 1)
                        if len(parts) != 2: continue
                        labels.append(0 if parts[0] == 'ham' else 1)
                        texts.append(parts[1])
                class_names = ['ham', 'spam']

            elif dataset_key == 'agnews':
                path = os.path.join(NLP_DATA, 'ag_news.csv')
                if not os.path.exists(path):
                    st.error(f"File not found: {path}")
                    st.stop()
                per_class = {0: [], 1: [], 2: [], 3: []}
                with open(path, encoding='utf-8') as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) < 3: continue
                        try: cls = int(row[0]) - 1
                        except: continue
                        if cls not in per_class: continue
                        per_class[cls].append(row[1].strip() + ' ' + row[2].strip())
                rnd.seed(42)
                for cls_id, txts in per_class.items():
                    sampled = rnd.sample(txts, min(2000, len(txts)))
                    texts.extend(sampled)
                    labels.extend([cls_id] * len(sampled))
                class_names = ['World', 'Sports', 'Business', 'Sci/Tech']

            elif dataset_key == 'imdb':
                base = os.path.join(NLP_DATA, 'aclImdb', 'train')
                if not os.path.exists(base):
                    st.error(f"IMDb folder not found: {base}\nMake sure aclImdb/ is in nlp/data/")
                    st.stop()
                for label_id, folder in [(0, 'neg'), (1, 'pos')]:
                    fp = os.path.join(base, folder)
                    files = os.listdir(fp)
                    rnd.seed(42)
                    for fname in rnd.sample(files, min(2500, len(files))):
                        with open(os.path.join(fp, fname), encoding='utf-8') as f:
                            texts.append(f.read().strip())
                        labels.append(label_id)
                class_names = ['negative', 'positive']

            st.write(f"✅ Loaded **{len(texts)}** samples | Classes: **{class_names}**")

            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )

            CLASSIFIERS = {
                'Naive Bayes':     MultinomialNB(),
                'LinearSVC':       LinearSVC(max_iter=2000),
                'Log. Regression': LogisticRegression(max_iter=1000, solver='saga'),
                'Random Forest':   RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
            }

            ngram_range = (ngram_min, ngram_max)
            accs, times_clf, clf_names = [], [], []
            best_pred, best_acc, best_name = None, 0.0, ''

            total = len(CLASSIFIERS)
            for i, (name, clf) in enumerate(CLASSIFIERS.items()):
                progress_nlp.progress(
                    int((i / total) * 80),
                    f"Training {name}..."
                )
                pipeline = Pipeline([
                    ('tfidf', TfidfVectorizer(
                        ngram_range=ngram_range,
                        max_features=max_features,
                        stop_words='english',
                        sublinear_tf=True,
                    )),
                    ('clf', clf),
                ])
                t0 = time.time()
                pipeline.fit(X_train, y_train)
                elapsed = time.time() - t0
                pred = pipeline.predict(X_test)
                acc = accuracy_score(y_test, pred)
                accs.append(acc)
                times_clf.append(elapsed)
                clf_names.append(name)
                if acc > best_acc:
                    best_acc = acc
                    best_pred = pred
                    best_name = name

            progress_nlp.progress(100, "Done!")

            # ── Results table ─────────────────────────────────────────────────
            st.subheader("📊 Results")
            df_nlp = pd.DataFrame({
                'Classifier': clf_names,
                'Accuracy':   [f"{a:.4f}" for a in accs],
                'Train Time': [f"{t:.2f}s" for t in times_clf],
            })
            st.dataframe(df_nlp, use_container_width=True, hide_index=True)
            st.success(f"🏆 Best: **{best_name}** with accuracy **{best_acc:.4f}**")

            # ── Plots ──────────────────────────────────────────────────────────
            st.subheader("📈 Charts")

            # Classifier comparison
            fig_a, (ax_a1, ax_a2) = plt.subplots(1, 2, figsize=(12, 4))
            colors = plt.cm.tab10(np.linspace(0, 1, len(clf_names)))
            bars1 = ax_a1.bar(clf_names, accs, color=colors, edgecolor='black', alpha=0.85)
            ax_a1.set_ylim(0, 1.05); ax_a1.set_ylabel("Accuracy"); ax_a1.set_title("Classifier Accuracy")
            plt.setp(ax_a1.get_xticklabels(), rotation=15, ha='right')
            for bar, v in zip(bars1, accs):
                ax_a1.text(bar.get_x() + bar.get_width()/2, v+0.01, f"{v:.3f}",
                           ha='center', va='bottom', fontsize=9)
            bars2 = ax_a2.bar(clf_names, times_clf, color=colors, edgecolor='black', alpha=0.85)
            ax_a2.set_ylabel("Train time (s)"); ax_a2.set_title("Training Time")
            plt.setp(ax_a2.get_xticklabels(), rotation=15, ha='right')
            for bar, v in zip(bars2, times_clf):
                ax_a2.text(bar.get_x() + bar.get_width()/2, v*1.01, f"{v:.2f}s",
                           ha='center', va='bottom', fontsize=9)
            plt.suptitle(f"Classifier Comparison — {dataset_choice}", fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.image(fig_to_st(fig_a))

            # Confusion matrix for best classifier
            cm = confusion_matrix(y_test, best_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
            fig_b, ax_b = plt.subplots(figsize=(6, 5))
            disp.plot(ax=ax_b, colorbar=True, cmap='Blues')
            ax_b.set_title(f"Confusion Matrix — {best_name}")
            plt.xticks(rotation=25, ha='right')
            plt.tight_layout()
            st.image(fig_to_st(fig_b))

            # Ngram study
            st.markdown("**N-gram range study (LinearSVC)**")
            ngram_configs = [(1,1), (1,2), (2,2), (1,3)]
            ngram_accs = []
            prog2 = st.progress(0, "Running ngram study...")
            for i, ng in enumerate(ngram_configs):
                prog2.progress(int((i/len(ngram_configs))*100))
                pipe = Pipeline([
                    ('tfidf', TfidfVectorizer(ngram_range=ng, max_features=max_features,
                                              stop_words='english', sublinear_tf=True)),
                    ('clf', LinearSVC(max_iter=2000)),
                ])
                pipe.fit(X_train, y_train)
                ngram_accs.append(accuracy_score(y_test, pipe.predict(X_test)))
            prog2.progress(100, "Done!")

            fig_c, ax_c = plt.subplots(figsize=(8, 4))
            colors_c = plt.cm.tab10(np.linspace(0, 1, len(ngram_configs)))
            bars_c = ax_c.bar([str(ng) for ng in ngram_configs], ngram_accs,
                              color=colors_c, edgecolor='black', alpha=0.85)
            ax_c.set_ylim(0, 1.05)
            ax_c.set_xlabel("ngram_range"); ax_c.set_ylabel("Accuracy (LinearSVC)")
            ax_c.set_title(f"N-gram Study — {dataset_choice}")
            for bar, v in zip(bars_c, ngram_accs):
                ax_c.text(bar.get_x() + bar.get_width()/2, v+0.01, f"{v:.3f}",
                          ha='center', va='bottom', fontsize=9)
            plt.tight_layout()
            st.image(fig_to_st(fig_c))

            # Max features study
            st.markdown("**Max features study (LinearSVC)**")
            feat_values = [500, 1000, 5000, 10000, None]
            feat_accs = []
            prog3 = st.progress(0, "Running max_features study...")
            for i, mf in enumerate(feat_values):
                prog3.progress(int((i/len(feat_values))*100))
                pipe = Pipeline([
                    ('tfidf', TfidfVectorizer(ngram_range=ngram_range, max_features=mf,
                                              stop_words='english', sublinear_tf=True)),
                    ('clf', LinearSVC(max_iter=2000)),
                ])
                pipe.fit(X_train, y_train)
                feat_accs.append(accuracy_score(y_test, pipe.predict(X_test)))
            prog3.progress(100, "Done!")

            fig_d, ax_d = plt.subplots(figsize=(9, 4))
            feat_labels = [str(v) if v else 'all' for v in feat_values]
            colors_d = plt.cm.tab10(np.linspace(0, 1, len(feat_values)))
            bars_d = ax_d.bar(feat_labels, feat_accs, color=colors_d, edgecolor='black', alpha=0.85)
            ax_d.set_ylim(0, 1.05)
            ax_d.set_xlabel("max_features"); ax_d.set_ylabel("Accuracy (LinearSVC)")
            ax_d.set_title(f"Max Features Study — {dataset_choice}")
            for bar, v in zip(bars_d, feat_accs):
                ax_d.text(bar.get_x() + bar.get_width()/2, v+0.01, f"{v:.3f}",
                          ha='center', va='bottom', fontsize=9)
            plt.tight_layout()
            st.image(fig_to_st(fig_d))

        else:
            st.info("👈 Choose a dataset and press **Run NLP** to start.")


# ══════════════════════════════════════════════════════════════════════════════
#  ABOUT TEAM TAB
# ══════════════════════════════════════════════════════════════════════════════

with tab_about:
    st.markdown("""
    <style>
    .team-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border: 1px solid #444;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 8px;
    }
    .team-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #e04;
        margin-bottom: 4px;
    }
    .team-subtitle {
        font-size: 1rem;
        color: #aaa;
        margin-bottom: 32px;
    }
    .member-name {
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 10px;
        color: #fff;
    }
    .member-role {
        font-size: 0.85rem;
        color: #aaa;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="team-title">🤖 AI Algorithm Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="team-subtitle">USV Suceava · Facultatea de Inginerie Electrică și Știința Calculatoarelor · 2025–2026</div>', unsafe_allow_html=True)

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.info("🎓 **Disciplină**\nInteligență Artificială")
    with col_info2:
        st.info("📅 **An universitar**\n2025 – 2026")
    with col_info3:
        st.info("🏫 **Facultatea**\nFIESC · USV Suceava")

    st.divider()
    st.subheader("👥 Echipa")

    TEAM = [
        {"name": "Murgu Georgiana",  "role": "TSP Algorithms",      "photo": None},
        {"name": "Cozma Lavinia-Cristina",  "role": "NLP Classification",   "photo": None},
        {"name": "Homiuc Daniel-Gheorghe",  "role": "Robotics Controller",  "photo": None},
    ]
    # ─────────────────────────────────────────────────────────────────────────

    cols = st.columns(len(TEAM))
    for col, member in zip(cols, TEAM):
        with col:
            if member["photo"] and os.path.exists(os.path.join(ROOT, member["photo"])):
                st.image(os.path.join(ROOT, member["photo"]), width=160)
            else:
                st.markdown(
                    "<div style='width:160px;height:160px;border-radius:50%;"
                    "background:#333;display:flex;align-items:center;justify-content:center;"
                    "font-size:3rem;margin:auto'>👤</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(f"<div class='member-name'>{member['name']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='member-role'>{member['role']}</div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("📦 Aplicația conține")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **TSP — Traveling Salesman Problem**
        - Backtracking (BKT) — exhaustiv cu branch-and-bound
        - Nearest Neighbour (NN) — greedy multistart
        - Hill Climbing (HC) — 2-opt cu random restarts
        - Simulated Annealing (SA) — cooling geometric
        - Genetic Algorithm (GA) — OX crossover, swap mutation
        """)
    with c2:
        st.markdown("""
        **NLP — Natural Language Processing**
        - SMS Spam Collection — clasificare spam/ham
        - AG News — clasificare știri în 4 categorii
        - IMDb Sentiment — analiză sentiment recenzii
        - Clasificatori: Naive Bayes, LinearSVC, Logistic Regression, Random Forest
        - Pipeline TF-IDF parametrizabil (ngram, max_features)
        """)