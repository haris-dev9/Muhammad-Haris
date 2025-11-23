import { GoogleGenAI } from "@google/genai";
import { TrainingClass, PredictionResult } from "../types";

// NOTE: In a real app, never expose keys in client code.
// The System Instruction mandates using process.env.API_KEY.
// We assume it's injected.

export const classifyWithGemini = async (
  imageBase64: string,
  classes: TrainingClass[]
): Promise<PredictionResult> => {
  if (!process.env.API_KEY) {
    throw new Error("API Key not found");
  }

  const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
  const classNames = classes.map(c => c.name).join(", ");
  
  // Clean base64 string if it has prefix
  const cleanBase64 = imageBase64.split(',')[1];

  const prompt = `
    I am providing an image. Classify this image into exactly one of the following classes: [${classNames}].
    Return a JSON object with two fields: "label" (the exact class name from the list) and "confidence" (a number between 0 and 1 indicating certainty).
    Do not add any markdown formatting.
  `;

  try {
    const response = await ai.models.generateContent({
      model: 'gemini-2.5-flash',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: 'image/jpeg',
              data: cleanBase64
            }
          },
          { text: prompt }
        ]
      },
      config: {
        responseMimeType: "application/json",
        temperature: 0.1
      }
    });

    const text = response.text;
    if (!text) throw new Error("No response from Gemini");

    const result = JSON.parse(text);
    
    // Fallback normalization
    return {
        label: result.label || "Unknown",
        confidence: result.confidence || 0.0
    };

  } catch (error) {
    console.error("Gemini Error:", error);
    return { label: "Error", confidence: 0 };
  }
};