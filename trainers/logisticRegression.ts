import { TrainingClass, ModelMetrics } from '../types';

let model: any = null;

export const trainLogisticRegression = async (
  classes: TrainingClass[], 
  onEpochEnd: (metrics: { loss: number, accuracy: number }) => void
): Promise<ModelMetrics> => {
  const tf = window.tf;

  // Prepare Data
  const inputs: number[][] = [];
  const labels: number[] = [];
  
  classes.forEach((c, index) => {
    c.samples.forEach(s => {
      if (s.features) {
        inputs.push(s.features);
        labels.push(index);
      }
    });
  });

  if (inputs.length === 0) throw new Error("No data to train");

  const xs = tf.tensor2d(inputs);
  const ys = tf.oneHot(tf.tensor1d(labels, 'int32'), classes.length);

  // Define Model: Single Dense Layer with Softmax (Multinomial Logistic Regression)
  model = tf.sequential();
  model.add(tf.layers.dense({
    units: classes.length,
    inputShape: [inputs[0].length], // 1024 from MobileNet
    activation: 'softmax',
    kernelInitializer: 'varianceScaling'
  }));

  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  const history = await model.fit(xs, ys, {
    epochs: 20,
    batchSize: 16,
    shuffle: true,
    validationSplit: 0.2,
    callbacks: {
      onEpochEnd: (epoch: number, logs: any) => {
        onEpochEnd({ loss: logs.loss, accuracy: logs.acc });
      }
    }
  });

  xs.dispose();
  ys.dispose();

  // Calculate simple confusion matrix on training data (approximation for demo)
  const evalResult = await predictLogistic(inputs);
  const matrix = Array(classes.length).fill(0).map(() => Array(classes.length).fill(0));
  
  evalResult.forEach((pred, i) => {
    const actual = labels[i];
    const predicted = pred.index;
    matrix[actual][predicted]++;
  });

  return {
    accuracy: history.history.acc[history.history.acc.length - 1],
    confusionMatrix: matrix,
    loss: history.history.loss,
    isTraining: false,
    isTrained: true,
  };
};

export const predictLogistic = async (features: number[][]): Promise<{ index: number, confidence: number }[]> => {
  if (!model) return [];
  const tf = window.tf;
  const xs = tf.tensor2d(features);
  const preds = model.predict(xs);
  const array = await preds.array();
  xs.dispose();
  preds.dispose();

  return array.map((p: number[]) => {
    const max = Math.max(...p);
    return { index: p.indexOf(max), confidence: max };
  });
};