// Simple test script to verify backend integration
import { signLanguageAPI } from './lib/api';

async function testBackend() {
  console.log('Testing backend integration...');
  
  try {
    // Test health check
    console.log('Testing health check...');
    const isHealthy = await signLanguageAPI.healthCheck();
    console.log('Health check result:', isHealthy);
    
    if (isHealthy) {
      // Test prediction with a dummy base64 image (1x1 pixel)
      console.log('Testing prediction endpoint...');
      const dummyImage = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
      
      try {
        const prediction = await signLanguageAPI.predictSign(dummyImage, 'ASL');
        console.log('Prediction result:', prediction);
      } catch (error) {
        console.log('Prediction error (expected with dummy image):', error);
      }
    }
    
  } catch (error) {
    console.error('Backend test failed:', error);
  }
}

// Export for use in browser console
(window as any).testBackend = testBackend;
console.log('Test function available as testBackend() in console');
