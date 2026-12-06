# AI Scam Shield — Detect. Explain. Prevent.

AI Scam Shield is a full-stack digital scam intelligence platform designed with an Indian-context defense focus, combining a 3D Three.js/React Three Fiber cybersecurity interface, calibrated ONNX machine learning inference, explainable token attribution, zero-execution URL threat analysis, and citizen scam awareness.

## Key Features

- **3D Interactive Cybersecurity Experience**: Three.js / React Three Fiber (`@react-three/fiber`, `@react-three/drei`) animated shield core, holographic telemetry rings, and network particle field with `prefers-reduced-motion` and WebGL error fallback.
- **7-Module Detection Backend**:
  1. `textAnalysisEngine.js` — Unicode normalization, EN/HI/TA script detection, URL/UPI/phone extraction, and OTP/PIN/card redaction.
  2. `scamPatternEngine.js` — Indian fraud tactic rules (UPI collect/PIN tricks, Digital Arrest impersonation, fake KYC, prepaid task jobs, courier customs, remote-access apps) plus protective advisory safeguards.
  3. `urlAnalysisEngine.js` — Zero-execution lexical inspection (brand typosquatting, punycode/IDN homographs, suspicious TLDs, shorteners, `.apk` downloads, `@` tricks).
  4. `threatIntelService.js` — Safe passive DNS A/MX resolution, RDAP domain registration age, and optional Google Safe Browsing API integration (with SSRF protection blocking private/localhost hosts).
  5. `mlClassifierService.js` — `onnxruntime-node` inference on exported `tfidf_logreg.onnx` + validation-fitted Platt calibration + per-token TF-IDF feature attribution.
  6. `riskAssessmentEngine.js` — Transparent `LOW RISK` / `MEDIUM RISK` / `HIGH RISK` verdict with separated ML probability vs structural indicator counts and calibrated uncertainty notices.
  7. `explainabilityAndPreventionEngine.js` — Highlighted suspicious spans, plain-language reasons, category-specific safe next steps, and Indian cybercrime reporting (`1930`, `cybercrime.gov.in`, `sancharsaathi.gov.in`).
- **Benchmarked ML Pipeline (`ml/`)**: Trains and evaluates Multinomial Naive Bayes, TF-IDF + Calibrated Logistic Regression (ONNX), Word+Char TF-IDF + Logistic Regression, and Multilingual MiniLM Transformer (ONNX) + Calibrated Head on stratified 70/15/15 splits (`UCI SMS Spam Collection` + `ml/data/indian_scam_corpus.csv`).

## Project Structure

- `client/` — React 18, Vite, Tailwind CSS v4, Three.js / React Three Fiber, Framer Motion, Recharts, Lucide React
- `server/` — Node.js, Express.js, Helmet, CORS, Rate Limiting, Zod, PostgreSQL (`pg`) with anonymized local JSON fallback, ONNX Runtime
- `ml/` — Dataset preparation, training, calibration, evaluation (`metrics.json`), and ONNX/explainability export

## Running Locally

### 1. Backend API
```bash
cd server
cp .env.example .env
npm install
npm test
npm run dev
```

### 2. Frontend Web App
```bash
cd client
npm install
npm run build
npm run dev
```

### 3. Reproducing ML Training & Evaluation
```bash
python ml/prepare_datasets.py
python ml/train_and_evaluate.py
```

## Security, Privacy & Honest Limitations

- **Never visits user-submitted URLs**: URL inspection is strictly lexical + optional passive DNS/RDAP/threat-intel metadata.
- **Automatic PII/OTP redaction**: OTPs, PINs, CVVs, passwords, and 12–19 digit card/account numbers are masked prior to saving anonymized summaries.
- **No safety guarantees**: Automated outputs assist human verification and cannot guarantee that any message or website is 100% safe.
- **Multilingual evaluation boundary**: English test evaluation spans 783 held-out samples; Hindi (`n=3`) and Tamil (`n=4`) test slices are small-sample benchmarks and surface explicit uncertainty notices in the UI.
