先人の売買法研究版 v4.0（非公式・研究用）

GitHub の従来 v3.0 の main.py を上書き。requirements.txt は従来と同じ。
Streamlit のサイドバーで「先人の売買法研究 v4.0」または従来 v3.0 を選択。
銘柄・分析日・期間を設定して実行。過去検証では全候補と翌始値確認、重複なしを比較。
GO は購入指示ではなく研究用候補。現時点の情報を過去に遡及適用しない。

ミネルヴィニ：公開されたトレンドテンプレートの価格7条件。52週=252本、1か月=21本、52週安値から30%（2013年版に基づく）または25%。RS Rating 70以上は利用者提供の時点別数値。代理は252共通本の対指数RS変化が正かつ10本平均以上。正式ランキングではない。
VCPは前日までの20/10/5本の非重複区間で値幅縮小（各0.8倍以下）、最後8%以内、出来高0.8倍以下を判定。突破出来高1.4倍、ピボット+2%以内、直前5本最安値の0.5%下をStop。これらは本研究の独自設定であり原著の固定公式ではない。
オニール：CAN SLIMのC（四半期EPS前年比25%以上）、A（3年CAGR25%以上と毎年増加）、N（新高値または新材料）、S（出来高の代理）、L（RS Rating70以上）、I（機関支持の手動判断）、M（市場MA50/200と20本騰落の代理）。完全なCAN SLIM再現ではない。N/S/L/I/Mの詳細評価には別データや裁量が必要。
フラットベースは直前25本、深さ15%以下、事前60本の最安値からベース直前終値が30%以上。カップ近似は40本＋5本ハンドルの固定窓。深さ12〜33%、ハンドル12%以内・上半分、左右の高値接近など。丸い底やベース段階、個々の形状を完全に認識しない。突破出来高は直前50本平均の1.4倍以上、上限ピボット+5%。調整後価格のため10セント加算なし。
オニールのStopは買値7%下。比較用にピボット20%利確も実装、同日両方到達はStop優先（始値での到達は先）。8週保有例外は未実装。5%損失上限と7%固定Stopは両立しないので、同方式は5%比較で0件になる。

CSV：known_date,rs_rating,eps_q_yoy_pct,eps_annual_cagr3_pct,annual_eps_rising,new_catalyst,institutional_support
同一銘柄の各時点の全項目を記載。EPSは比較期間の利益が正で有効な成長率のみ。年間EPS増加、新材料、機関投資家支持は1/0/空欄。空欄は不明。日付は実際に情報を知った日。翌日以降のみ使用し、RSは7日、他は120日で失効（研究設定）。データの正確性・公表日をプログラムは独立確認しない。CSVなしなら入力併用方式はGOなし。

検証：翌始値から5/10/20本の終値、片道費用、初期逆行、Stop、保有期間重複なし。保有期間は固定、複利・実資産運用なし。翌始値を見て同値で約定する仮定。税・為替・滑り・決算前手仕舞い・業種は未反映。取引所カレンダー・短縮取引・市場間時差の調整なし。調整後OHLCVはデータ提供元に依存。

参考資料（非公式実装）：
Mark Minervini, Trade Like a Stock Market Wizard (2013), Think and Trade Like a Champion (2017).
https://fliphtml5.com/llsnj/gtup/Mark_Minervini_-_Trade_Like_a_Stock_Market_Wizard__How_to_Achieve_Super_Performance_in_Stocks_in_Any_Market-McGraw-Hill_Education_%282013%29/94/
https://www.aaii.com/journal/article/building-a-stock-screen-on-oneils-fourth-edition-of-can-slim-approach
https://www.aaii.com/journal/article/william-oneil-can-slim-approach-to-selecting-growth-stocks
https://www.investors.com/how-to-invest/investors-corner/growth-stock-synopsys-blasted-from-this-bullish-pattern-found-in-many-market-winners/
https://www.investors.com/how-to-invest/investors-corner/amazon-stock-chart-patterns/
https://www.investors.com/how-to-invest/investors-corner/when-to-take-profits-in-stocks-knowing-right-time-is-key-to-learning-how-to-invest/

自動テスト: python -m unittest test_masters -v （新規7項目）。全テスト: python -m unittest discover -v（旧版の長期テストは時間がかかります）。実市場データ・Streamlit実機未確認。
