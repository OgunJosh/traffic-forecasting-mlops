from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Any, List, Optional
import mlflow
import pandas as pd
from datetime import datetime
import uvicorn
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Traffic IoT Forecasting API",
    description="AutoML-powered time series forecasting for traffic data",
    version="1.0.0"
)

# Global variable to store the loaded model
model: Any = None
def create_features(df):
    """Add all date features AutoML expects"""
    df = df.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["quarter"] = df.index.quarter
    df["month"] = df.index.month
    df["year"] = df.index.year
    df["dayofyear"] = df.index.dayofyear
    df["dayofmonth"] = df.index.day
    df["weekofyear"] = df.index.isocalendar().week
    return df

def add_lags_with_history(df, historical_data):
    """Use client-provided recent history for lags"""
    hist_df = pd.DataFrame(historical_data).set_index('DateTime')
    hist_df.index = pd.to_datetime(hist_df.index)
    hist_df['Junction'] = df['Junction'].iloc[0]  # Same junction
    
    # Combine history + forecast period
    full_df = pd.concat([hist_df, df.reset_index()]).set_index('DateTime')
    full_df = create_features(full_df)
    
    # Add lags using full history
    full_df = add_lags(full_df)
    
    return full_df.loc[df.index]  # Return only forecast period

def add_lags_iterative(df, junction, start_dt, lags=(24, 48, 72)):
    """Iterative forecasting: predict → use as lag for next step"""
    df = df.copy()
    predictions = []
    
    for i in range(len(df)):
        # For first prediction, use zeros or last known (fallback)
        if i == 0:
            for lag_h in lags:
                lag_col = f"lag_{lag_h}h"
                df.loc[df.index[i], lag_col] = 0.0  # Or last known value
        
        # Predict this step
        X_step = df.drop(columns=['Vehicles']).loc[[df.index[i]]]
        pred = model.forecast(X_step)[0]
        predictions.append(pred)
        
        # Use prediction for future lags
        for lag_h in lags:
            future_time = df.index[i] + pd.Timedelta(f"{lag_h} hours")
            if future_time in df.index[1:]:
                lag_idx = df.index.get_loc(future_time)
                lag_col = f"lag_{lag_h}h"
                df.loc[df.index[lag_idx], lag_col] = pred
    
    df['Vehicles'] = predictions  # For next iteration
    df = add_lags(df)  # Final lag computation
    
    return df

def add_lags(df, target_col="Vehicles", lags=(24, 48, 72)):
    """Standard lag creation (for historical data)"""
    df = df.copy()
    logger.info(f"columns - {df.columns}")
    target_map = df[target_col].to_dict()
    for h in lags:
        col = f"lag_{h}h"
        df[col] = (df.index - pd.Timedelta(f"{h} hours")).map(target_map)
    return df

# Pydantic models for request/response
class ForecastRequest(BaseModel):
    junction: str = Field(..., description="Junction identifier")
    start_datetime: str = Field(..., description="Start datetime in ISO format (YYYY-MM-DD HH:MM:SS)")
    forecast_horizon: int = Field(24, description="Number of periods to forecast", ge=1, le=168)
    
    class Config:
        json_schema_extra = {
            "example": {
                "junction": "1",
                "start_datetime": "2024-01-01 00:00:00",
                "forecast_horizon": 24
            }
        }

class ForecastResponse(BaseModel):
    junction: str
    predictions: List[float]
    timestamps: List[str]
    forecast_horizon: int
    model_version: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str

# Model loading
def load_model():
    """Load the MLflow model from Azure ML"""
    global model
    try:
        model_path = "./model/INPUT_model_path"
        model = mlflow.pyfunc.load_model(model_path)
        logger.info(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False

@app.on_event("startup")
async def startup_event():
    """Load model when API starts"""
    logger.info("Starting up API...")   
    success = load_model()
    if not success:
        logger.warning("Model not loaded. API running in degraded mode.")

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Traffic IoT Forecasting API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "forecast": "/forecast",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        timestamp=datetime.now().isoformat()
    )

@app.post("/forecast", response_model=ForecastResponse)
async def forecast(request: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    input_data: Optional[pd.DataFrame] = None
    try:
        start_dt = pd.to_datetime(request.start_datetime)
        
        # Create input matching EXACTLY your training schema
        input_data = pd.DataFrame({
            'DateTime': pd.date_range(start=start_dt, periods=request.forecast_horizon, freq='H'),  # Keep as COLUMN
            'Junction': request.junction,  # Single value for all rows
            'Vehicles': 0.0  # Placeholder target
        })
        
        # Add ALL training features (DateTime stays as column)
        input_data['hour'] = input_data['DateTime'].dt.hour
        input_data['dayofweek'] = input_data['DateTime'].dt.dayofweek
        input_data['quarter'] = input_data['DateTime'].dt.quarter
        input_data['month'] = input_data['DateTime'].dt.month
        input_data['year'] = input_data['DateTime'].dt.year
        input_data['dayofyear'] = input_data['DateTime'].dt.dayofyear
        input_data['dayofmonth'] = input_data['DateTime'].dt.day
        input_data['weekofyear'] = input_data['DateTime'].dt.isocalendar().week
        
        # Add lag placeholders (model.forecast() will fill these)
        input_data['lag_24h'] = 0.0
        input_data['lag_48h'] = 0.0
        input_data['lag_72h'] = 0.0
        
        # Use AutoML's built-in forecasting (handles everything)
        predictions = model.forecast(input_data)
        forecast_values = predictions[0]
        
        return ForecastResponse(
            junction=request.junction,
            predictions=forecast_values,
            timestamps=input_data['DateTime'].dt.strftime('%Y-%m-%dT%H:%M:%S').tolist(),
            forecast_horizon=request.forecast_horizon,
            model_version="2"
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(f"Input columns: {input_data.columns.tolist() if input_data is not None else 'N/A'}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Get model metadata
        return {
            "model_loaded": True,
            "model_type": str(type(model)),
            "metadata": getattr(model, "metadata", {})
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")

if __name__ == "__main__":
    # Run the API
    uvicorn.run(
        "app:app",  
        host="0.0.0.0",
        port=8000,
        reload=True  # Set to False in production
    )