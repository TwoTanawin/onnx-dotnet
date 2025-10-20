using System;
using System.Linq;
using System.Collections.Generic;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

class Program
{
    static void Main(string[] args)
    {
        string onnxPath = @"E:\Two\Machine-Learning\rust-inf\py\src\models\signal_predictor.onnx";

        // Load model
        using var session = new InferenceSession(onnxPath);

        // Example data (like np.sin(...))
        float[] latestSequence = Enumerable.Range(0, 20)
                                           .Select(i => (float)Math.Sin(i * 0.1))
                                           .ToArray();

        float prediction = PredictWithOnnx(session, latestSequence);
        Console.WriteLine($"Next predicted signal value (ONNX): {prediction}");
    }

    static float PredictWithOnnx(InferenceSession session, float[] latestSequence)
    {
        int N = latestSequence.Length;
        var inputTensor = new DenseTensor<float>(new[] { 1, N });
        for (int i = 0; i < N; i++)
            inputTensor[0, i] = latestSequence[i];

        string inputName = session.InputMetadata.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
        };

        using var results = session.Run(inputs);
        var resultTensor = results.First().AsEnumerable<float>().ToArray();
        return resultTensor[0];
    }
}
