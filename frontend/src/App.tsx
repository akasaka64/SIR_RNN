import { useState } from 'react';

type TabKey = 'data' | 'dataset' | 'training' | 'results' | 'inference';

const TABS: { key: TabKey; label: string }[] = [
  { key: 'data', label: '1. データ管理' },
  { key: 'dataset', label: '2. データセット管理' },
  { key: 'training', label: '3. 学習・評価' },
  { key: 'results', label: '4. 結果確認' },
  { key: 'inference', label: '5. 推論' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('data');

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>SIR_RNN 食品・状態推定実験ツール</h1>
          <p className="app-subtitle">電子レンジIR温度時系列 (8×8 / 32×32) 実験ワークベンチ</p>
        </div>
        <nav className="app-tabs" aria-label="画面切替">
          {TABS.map((tab) => (
            <button
              key={tab.key}
              type="button"
              className={activeTab === tab.key ? 'tab-btn active' : 'tab-btn'}
              onClick={() => setActiveTab(tab.key)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="app-main">
        <section className="panel">
          <h2>{TABS.find((t) => t.key === activeTab)?.label}</h2>
          <p>プロジェクトスキャフォールド準備完了。APIプロキシ (/api → http://127.0.0.1:8000) 設定済み。</p>
        </section>
      </main>
    </div>
  );
}
