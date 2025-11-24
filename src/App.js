import React, { useEffect, useMemo, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import "./index.css";

export default function App() {
  const [raw, setRaw] = useState([]);
  const [products, setProducts] = useState([]);
  const [predictionReady, setPredictionReady] = useState(false);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all"); // all | reorder | ok

  // Fetch from local API (public/products.json)
  useEffect(() => {
    fetch("/products.json")
      .then((res) => res.json())
      .then((data) => {
        setRaw(data);
      })
      .catch((err) => {
        console.error("Failed to fetch products:", err);
      });
  }, []);

  // Expand to >= 100 items with small variations
  useEffect(() => {
    if (raw.length === 0) return;
    const expanded = [];
    const times = Math.ceil(120 / raw.length); // target ~120
    for (let i = 0; i < times; i++) {
      raw.forEach((p, idx) => {
        const jitter = (i + idx) % 7; // small deterministic variation
        expanded.push({
          name: `${p.name} • Batch ${i + 1}`,
          inventory: Math.max(0, p.inventory - jitter + (idx % 3)),
          avgSalesPerWeek: Math.max(1, p.avgSalesPerWeek + (jitter % 2) - (idx % 2)),
          daysToReplenish: Math.max(1, p.daysToReplenish + (jitter % 3) - (idx % 3)),
        });
      });
    }
    setProducts(expanded.slice(0, 120));
  }, [raw]);

  // Simple TensorFlow binary classifier (inventory, avgSales, leadTime)
  const trainModel = async () => {
    // Build small training set from the first few products using a clear heuristic label
    const sample = products.slice(0, 24);
    if (sample.length < 12) return;

    const X = tf.tensor2d(
      sample.map((p) => [p.inventory, p.avgSalesPerWeek, p.daysToReplenish])
    );

    // Heuristic label: reorder if inventory < avgSalesPerWeek * (leadTime / 7)
    const y = tf.tensor2d(
      sample.map((p) => {
        const weeklyNeed = p.avgSalesPerWeek * (p.daysToReplenish / 7);
        return [p.inventory < weeklyNeed ? 1 : 0];
      })
    );

    const model = tf.sequential();
    model.add(tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" }));
    model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
    model.compile({ optimizer: "adam", loss: "binaryCrossentropy" });

    await model.fit(X, y, { epochs: 60, shuffle: true });

    // Predict for all products and annotate
    const Xall = tf.tensor2d(
      products.map((p) => [p.inventory, p.avgSalesPerWeek, p.daysToReplenish])
    );
    const preds = model.predict(Xall);
    const values = await preds.data();
    const annotated = products.map((p, i) => ({
      ...p,
      suggestion: values[i] > 0.5 ? "Reorder" : "No Reorder",
      score: Number(values[i].toFixed(3)),
    }));
    setProducts(annotated);
    setPredictionReady(true);
  };

  // Fallback pure heuristic (no ML) if needed
  const applyHeuristic = () => {
    const annotated = products.map((p) => {
      const weeklyNeed = p.avgSalesPerWeek * (p.daysToReplenish / 7);
      return {
        ...p,
        suggestion: p.inventory < weeklyNeed ? "Reorder" : "No Reorder",
        score: Number((p.inventory / weeklyNeed).toFixed(3)),
      };
    });
    setProducts(annotated);
    setPredictionReady(true);
  };

  const filtered = useMemo(() => {
    return products
      .filter((p) =>
        p.name.toLowerCase().includes(query.trim().toLowerCase())
      )
      .filter((p) =>
        filter === "all" ? true : filter === "reorder" ? p.suggestion === "Reorder" : p.suggestion === "No Reorder"
      );
  }, [products, query, filter]);

  return (
    <div>
      <header className="header">
        <div className="logo" aria-hidden="true" />
        <div>
          <div className="title">🌸 Forecast • Jaidel Flores</div>
          <div className="meta">BSCS — 3rd Year • Inventory Reorder Dashboard</div>
        </div>
      </header>

      <main className="container">
        <div className="card">
          <p className="meta">
            This dashboard fetches products from a local API and suggests whether to reorder based on inventory, average weekly sales, and lead time.
          </p>

          <div className="controls">
            <input
              className="search"
              placeholder="Search product name..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button onClick={trainModel}>Run ML Prediction</button>
            <button onClick={applyHeuristic}>Use Heuristic</button>
            <button onClick={() => setFilter("all")}>Show: All</button>
            <button onClick={() => setFilter("reorder")}>Show: Reorder</button>
            <button onClick={() => setFilter("ok")}>Show: No Reorder</button>
          </div>
        </div>

        <section className="grid">
          {filtered.map((p, i) => (
            <div key={i} className="card item">
              <h4>{p.name}</h4>
              <div className="meta">
                Inventory: <strong>{p.inventory}</strong> • Avg sales/wk: <strong>{p.avgSalesPerWeek}</strong> • Lead time (days): <strong>{p.daysToReplenish}</strong>
              </div>
              <div>
                <span className={`badge ${p.suggestion === "Reorder" ? "reorder" : "ok"}`}>
                  {p.suggestion || "Not predicted"}
                </span>
                {typeof p.score === "number" && (
                  <span style={{ marginLeft: 8 }} className="meta">Score: {p.score}</span>
                )}
              </div>
            </div>
          ))}
        </section>

        <footer className="footer">
          <span className="meta">Made by Jaidel Flores • BSCS 3rd Year • 2025</span>
          <span className="meta">Products loaded: {products.length} • Showing: {filtered.length}</span>
        </footer>
      </main>
    </div>
  );
}
