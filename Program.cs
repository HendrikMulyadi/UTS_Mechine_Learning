using System;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace NewsClassification
{
    // Struktur data sesuai dataset fake_news_dataset.csv
    public class NewsData
    {
        [LoadColumn(0)] public string Text { get; set; } = string.Empty;  // isi berita
        [LoadColumn(1)] public string Label { get; set; } = string.Empty; // label: "fake" atau "true"
    }

    public class NewsPrediction
    {
        [ColumnName("PredictedLabel")] public string PredictedLabel { get; set; } = string.Empty;
    }

    class Program
    {
        static void Main(string[] args)
        {
            // Inisialisasi MLContext
            var mlContext = new MLContext(seed: 0);

            // Lokasi dataset (ubah sesuai file gabungan kamu)
            string dataPath = Path.Combine(Environment.CurrentDirectory, "data", "fake_news_dataset.csv");

            if (!File.Exists(dataPath))
            {
                Console.WriteLine($"❌ Dataset tidak ditemukan di {dataPath}");
                return;
            }

            Console.WriteLine($"📂 Memuat dataset dari: {dataPath}");

            // Load data
            var dataView = mlContext.Data.LoadFromTextFile<NewsData>(
                path: dataPath,
                hasHeader: true,
                separatorChar: ',');

            // Batasi jumlah data agar tidak kehabisan memori
            var limitedData = mlContext.Data.TakeRows(dataView, 10000); 

            // Split data 80% train, 20% test
            var split = mlContext.Data.TrainTestSplit(limitedData, testFraction: 0.2);

            // Pipeline training sederhana
            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("LabelKey", nameof(NewsData.Label))
                .Append(mlContext.Transforms.Text.FeaturizeText("Features", nameof(NewsData.Text)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                    labelColumnName: "LabelKey",
                    featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel", "LabelKey"))
                .AppendCacheCheckpoint(mlContext);

            Console.WriteLine("\n🚀 Training model ...");

            // Latih model
            var model = pipeline.Fit(split.TrainSet);

            // Evaluasi model
            var predictions = model.Transform(split.TestSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "LabelKey");

            Console.WriteLine($"\n✅ Akurasi: {metrics.MacroAccuracy:P2}");
            Console.WriteLine($"ℹ️ Log Loss: {metrics.LogLoss:F4}");

            // Simpan model
            string modelPath = Path.Combine(Environment.CurrentDirectory, "newsModel.zip");
            mlContext.Model.Save(model, split.TrainSet.Schema, modelPath);
            Console.WriteLine($"\n💾 Model berhasil disimpan ke: {modelPath}");

            // Uji prediksi
            var predictor = mlContext.Model.CreatePredictionEngine<NewsData, NewsPrediction>(model);

            Console.WriteLine("\n=== 🔍 Uji Prediksi ===");
            var sample = new NewsData
            {
                Text = "Pemerintah mengumumkan kebijakan ekonomi baru untuk meningkatkan ekspor."
            };
            var result = predictor.Predict(sample);

            Console.WriteLine($"📰 Teks: {sample.Text}");
            Console.WriteLine($"📊 Prediksi Kategori: {result.PredictedLabel}");
        }
    }
}
