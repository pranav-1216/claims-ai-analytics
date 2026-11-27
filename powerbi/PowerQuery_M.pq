// Power Query M starter snippets.
// In Power BI Desktop, create a text parameter named pExportFolder whose value is
// the full path to this project's outputs/bi_exports folder.
// Then create a blank query named fnLoadCsv and paste the function below.

(folder as text, fileName as text) as table =>
let
    Source = Csv.Document(
        File.Contents(folder & "/" & fileName & ".csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    PromotedHeaders

// Example individual table query (create a separate blank query named claims_scored):
// let
//     Source = fnLoadCsv(pExportFolder, "claims_scored"),
//     Typed = Table.TransformColumnTypes(Source, {
//         {"claim_id", type text},
//         {"provider_id", type text},
//         {"billed_amount", type number},
//         {"status", type text},
//         {"rejection_risk", type number},
//         {"risk_tier", type text}
//     })
// in
//     Typed
//
// Repeat the example for monthly_trend, rejection_by_reason, anomalies,
// risk_tiers, feature_importance, process_variants, bottlenecks,
// dq_report, nlp_extraction_eval, and provider_billing_vs_peers.
// The column names are those emitted by run_pipeline.py.
