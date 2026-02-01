interface PredictionResponse {
  prediction: string;
  confidence: number;
  language: string;
  timestamp?: string;
}

interface PredictionRequest {
  image_base64: string; // base64 encoded image
  selected_language: 'ASL' | 'ISL' | 'BSL';
}

class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
    public code?: string
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

class SignLanguageAPI {
  private baseURL: string;

  constructor() {
    this.baseURL = import.meta.env.VITE_BACKEND_URL || 'http://127.0.0.1:8000';
  }

  private async handleResponse(response: Response): Promise<PredictionResponse> {
    if (!response.ok) {
      let errorMessage = `HTTP ${response.status}`;
      let errorCode: string | undefined;

      try {
        const errorData = await response.json();
        errorMessage = errorData.detail || errorData.message || errorMessage;
        errorCode = errorData.code;
      } catch {
        // If JSON parsing fails, use status text
        errorMessage = response.statusText || errorMessage;
      }

      throw new ApiError(errorMessage, response.status, errorCode);
    }

    const data = await response.json();
    
    // Validate response structure
    if (typeof data.prediction !== 'string' || 
        typeof data.confidence !== 'number' || 
        typeof data.language !== 'string') {
      throw new ApiError('Invalid response format from server');
    }

    return data;
  }

  async predictSign(imageFrame: string, selectedLanguage: 'ASL' | 'ISL' | 'BSL'): Promise<PredictionResponse> {
    try {
      // Validate inputs
      if (!imageFrame || typeof imageFrame !== 'string') {
        throw new ApiError('Invalid image frame provided');
      }

      if (!['ASL', 'ISL', 'BSL'].includes(selectedLanguage)) {
        throw new ApiError('Invalid language selection. Must be ASL, ISL, or BSL');
      }

      const requestBody: PredictionRequest = {
        image_base64: imageFrame,
        selected_language: selectedLanguage
      };

      const response = await fetch(`${this.baseURL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
        // Add timeout to prevent hanging
        signal: AbortSignal.timeout(10000), // 10 second timeout
      });

      return await this.handleResponse(response);
    } catch (error) {
      if (error instanceof ApiError) {
        throw error;
      }

      // Handle network errors, timeouts, etc.
      if (error instanceof Error) {
        if (error.name === 'AbortError') {
          throw new ApiError('Request timed out. Please check your connection.');
        }
        if (error.message.includes('fetch')) {
          throw new ApiError('Unable to connect to the backend server. Please ensure it is running.');
        }
      }

      throw new ApiError('An unexpected error occurred while processing your request.');
    }
  }

  // Health check method to verify backend is accessible
  async healthCheck(): Promise<boolean> {
    try {
      const response = await fetch(`${this.baseURL}/`, {
        method: 'GET',
        signal: AbortSignal.timeout(5000), // 5 second timeout
      });
      return response.ok;
    } catch {
      return false;
    }
  }
}

// Export singleton instance
export const signLanguageAPI = new SignLanguageAPI();
export type { PredictionResponse, PredictionRequest };
export { ApiError };
