"""
Local Docs Retrieval Q&A (TF-IDF)
- Indexes all .txt/.md files in a folder and answers queries with top-k passages
- Visualizes scores as a bar chart
Usage:
  python 09_local_retrieval_qa.py docs_folder "your question here"
Dependencies: scikit-learn, matplotlib
"""
import sys, os, glob, matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_docs(folder):
    texts, names = [], []
    for path in glob.glob(os.path.join(folder, "**/*.*"), recursive=True):
        if path.lower().endswith((".txt",".md",".py",".rst")):
            names.append(path)
            texts.append(open(path, encoding="utf-8", errors="ignore").read())
    return names, texts

if __name__ == "__main__":
    if len(sys.argv)<3: print(__doc__); sys.exit(0)
    folder, query = sys.argv[1], sys.argv[2]
    names, texts = load_docs(folder)
    vec = TfidfVectorizer(stop_words="english").fit(texts + [query])
    X = vec.transform(texts); q = vec.transform([query])
    scores = cosine_similarity(q, X).ravel()
    top = scores.argsort()[::-1][:10]
    for i in top[:3]:
        print("\n==>", names[i], f"(score={scores[i]:.3f})")
        print(texts[i][:500], "...")
    plt.figure()
    plt.bar(list(range(len(top))), scores[top])
    plt.title("Top Document Scores")
    plt.xlabel("rank"); plt.ylabel("cosine")
    plt.show()
