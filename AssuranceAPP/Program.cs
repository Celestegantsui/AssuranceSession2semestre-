using AssuranceAPP;
using Microsoft.ML;

var mlContext = new MLContext(seed: 0);

var dataPath = Path.Combine(AppContext.BaseDirectory, "Sinistres_Assurance_Fraude_MLNET.csv");
if (!File.Exists(dataPath))
{
    dataPath = Path.Combine(Directory.GetCurrentDirectory(), "Sinistres_Assurance_Fraude_MLNET.csv");
}

if (!File.Exists(dataPath))
{
    dataPath = MLModel1.RetrainFilePath;
}

Console.WriteLine("=== Entraînement et évaluation - Détection de fraude ===");
Console.WriteLine($"Fichier de données : {dataPath}");
Console.WriteLine();

var data = MLModel1.LoadIDataViewFromFile(
    mlContext,
    dataPath,
    MLModel1.RetrainSeparatorChar,
    MLModel1.RetrainHasHeader,
    MLModel1.RetrainAllowQuoting);

var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 0);
Console.WriteLine("Entraînement du modèle en cours...");
var model = MLModel1.RetrainModel(mlContext, split.TrainSet);

Console.WriteLine("Évaluation sur le jeu de test (20%)...");
MLModel1.EvaluateAndPrintMetrics(mlContext, split.TestSet, model);

var modelOutputPath = Path.Combine(AppContext.BaseDirectory, "MLModel1.mlnet");
MLModel1.SaveModel(mlContext, model, split.TrainSet, modelOutputPath);
Console.WriteLine();
Console.WriteLine($"Modèle sauvegardé : {modelOutputPath}");
