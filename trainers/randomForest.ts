import { TrainingClass, ModelMetrics } from '../types';

// Simple Decision Tree Node
interface Node {
  featureIndex?: number;
  threshold?: number;
  left?: Node;
  right?: Node;
  value?: number; // Class index if leaf
  isLeaf: boolean;
  classCounts?: number[];
}

class SimpleDecisionTree {
  root: Node | null = null;
  maxDepth: number;
  
  constructor(maxDepth: number = 5) {
    this.maxDepth = maxDepth;
  }

  train(features: number[][], labels: number[], numClasses: number) {
    this.root = this.buildTree(features, labels, 0, numClasses);
  }

  // Simplified splitting: Randomly select features, find random split, check impurity (Gini)
  // This is closer to ExtraTrees which is faster and good for high-dim data like embeddings
  private buildTree(features: number[][], labels: number[], depth: number, numClasses: number): Node {
    const numSamples = features.length;
    const numFeatures = features[0].length;
    
    // Check leaf conditions
    const uniqueLabels = new Set(labels);
    if (uniqueLabels.size === 1 || depth >= this.maxDepth || numSamples < 2) {
      return this.createLeaf(labels, numClasses);
    }

    let bestGini = Infinity;
    let bestSplit: { featureIndex: number, threshold: number, leftIdxs: number[], rightIdxs: number[] } | null = null;

    // Try a few random features and thresholds
    const trials = 20; // Number of random splits to try at each node
    for (let i = 0; i < trials; i++) {
      const featIdx = Math.floor(Math.random() * numFeatures);
      // Pick two random samples to find a range
      const r1 = Math.floor(Math.random() * numSamples);
      const threshold = features[r1][featIdx];

      const leftIdxs: number[] = [];
      const rightIdxs: number[] = [];
      
      for(let j=0; j<numSamples; j++) {
        if (features[j][featIdx] < threshold) leftIdxs.push(j);
        else rightIdxs.push(j);
      }

      if (leftIdxs.length === 0 || rightIdxs.length === 0) continue;

      const gini = this.calculateGini(labels, leftIdxs, rightIdxs, numClasses);
      if (gini < bestGini) {
        bestGini = gini;
        bestSplit = { featureIndex: featIdx, threshold, leftIdxs, rightIdxs };
      }
    }

    if (!bestSplit) return this.createLeaf(labels, numClasses);

    const leftFeatures = bestSplit.leftIdxs.map(i => features[i]);
    const leftLabels = bestSplit.leftIdxs.map(i => labels[i]);
    const rightFeatures = bestSplit.rightIdxs.map(i => features[i]);
    const rightLabels = bestSplit.rightIdxs.map(i => labels[i]);

    return {
      isLeaf: false,
      featureIndex: bestSplit.featureIndex,
      threshold: bestSplit.threshold,
      left: this.buildTree(leftFeatures, leftLabels, depth + 1, numClasses),
      right: this.buildTree(rightFeatures, rightLabels, depth + 1, numClasses)
    };
  }

  private createLeaf(labels: number[], numClasses: number): Node {
    const counts = Array(numClasses).fill(0);
    labels.forEach(l => counts[l]++);
    const maxCount = Math.max(...counts);
    return {
      isLeaf: true,
      value: counts.indexOf(maxCount),
      classCounts: counts
    };
  }

  private calculateGini(allLabels: number[], leftIdxs: number[], rightIdxs: number[], numClasses: number): number {
    const getGini = (idxs: number[]) => {
      const counts = Array(numClasses).fill(0);
      idxs.forEach(i => counts[allLabels[i]]++);
      const sum = idxs.length;
      let impurity = 1;
      for(const c of counts) {
        const prob = c / sum;
        impurity -= prob * prob;
      }
      return impurity;
    };
    
    const lGini = getGini(leftIdxs);
    const rGini = getGini(rightIdxs);
    const total = leftIdxs.length + rightIdxs.length;
    return (leftIdxs.length / total) * lGini + (rightIdxs.length / total) * rGini;
  }

  predict(feature: number[]): number[] { // Returns probabilities/votes
    let node = this.root;
    while(node && !node.isLeaf) {
      if (feature[node.featureIndex!] < node.threshold!) {
        node = node.left!;
      } else {
        node = node.right!;
      }
    }
    if (!node || !node.classCounts) return [];
    // Normalize counts to prob
    const total = node.classCounts.reduce((a, b) => a + b, 0);
    return node.classCounts.map(c => c / total);
  }
}

let forest: SimpleDecisionTree[] = [];
const NUM_TREES = 15;

export const trainRandomForest = async (
    classes: TrainingClass[],
    onProgress: (progress: number) => void
): Promise<ModelMetrics> => {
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

    if (inputs.length === 0) throw new Error("No data");

    forest = [];
    
    // Train Ensemble
    for (let i = 0; i < NUM_TREES; i++) {
        // Bootstrap sample (simple version: shuffle and take 80%)
        const tree = new SimpleDecisionTree(6); // Depth 6
        tree.train(inputs, labels, classes.length);
        forest.push(tree);
        onProgress(((i + 1) / NUM_TREES) * 100);
        await new Promise(r => setTimeout(r, 10)); // Yield to UI
    }

    // Evaluate
    const matrix = Array(classes.length).fill(0).map(() => Array(classes.length).fill(0));
    let correct = 0;
    const preds = await predictRF(inputs);
    
    preds.forEach((p, i) => {
        if (p.index === labels[i]) correct++;
        matrix[labels[i]][p.index]++;
    });

    return {
        accuracy: correct / labels.length,
        confusionMatrix: matrix,
        isTraining: false,
        isTrained: true
    };
};

export const predictRF = async (features: number[][]): Promise<{ index: number, confidence: number }[]> => {
    if (forest.length === 0) return [];

    return features.map(feat => {
        const votes = Array(forest[0].root?.classCounts?.length || 0).fill(0);
        forest.forEach(tree => {
            const probs = tree.predict(feat);
            probs.forEach((p, idx) => votes[idx] += p);
        });
        
        // Normalize
        const totalVotes = votes.reduce((a, b) => a + b, 0);
        const confidences = votes.map(v => v / totalVotes);
        const max = Math.max(...confidences);
        return { index: confidences.indexOf(max), confidence: max };
    });
};