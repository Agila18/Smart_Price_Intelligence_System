import random

def explain_prediction(product_name, trend, volatility, seasonal_pattern=None, spike_alert=None):
    """
    Template-based Natural Language Generation (NLG) engine to explain the 'why' behind ML predictions.
    
    Args:
        product_name (str): e.g. "Tomato"
        trend (str): "increasing", "decreasing", "stable", or "unknown"
        volatility (str): "low", "medium", "high", or "unknown"
        seasonal_pattern (str, optional): A string describing historical context.
        spike_alert (str, optional): An alert string if an immediate spike is detected.
        
    Returns:
        str: A human-readable explanatory paragraph.
    """
    
    # 1. Base trend explanation
    trend_sentences = []
    
    if trend == 'increasing':
        trend_sentences = [
            f"{product_name} prices are currently projected to rise.",
            f"Forecasting models indicate an upward price trend for {product_name}.",
            f"We are observing increasing price momentum for {product_name}."
        ]
    elif trend == 'decreasing':
        trend_sentences = [
            f"Good news: {product_name} prices are trending downward.",
            f"Forecasting models indicate a price drop is likely for {product_name}.",
            f"We are observing decreasing price momentum for {product_name}."
        ]
    elif trend == 'stable':
        trend_sentences = [
            f"{product_name} prices appear stable and consistent right now.",
            f"Our models show steady pricing with no major trajectory shifts for {product_name}.",
            f"Pricing for {product_name} is remaining flat based on recent trends."
        ]
    else:
        trend_sentences = [
            f"Recent data for {product_name} does not show a definitive upward or downward trend."
        ]
        
    explanation = random.choice(trend_sentences) + " "
    
    # 2. Add seasonal context if present and relevant
    if seasonal_pattern and "Insufficient" not in seasonal_pattern and "Building" not in seasonal_pattern:
        explanation += f"This aligns with historical context: {seasonal_pattern.lower().strip('.')}. "
        
    # 3. Add Volatility insight
    volatility_str = ""
    if volatility == 'high':
         volatility_str = f"However, current market volatility for {product_name} is very high, meaning sudden daily swings are highly possible. "
    elif volatility == 'medium':
         volatility_str = f"Market volatility is currently medium, so expect normal, moderate daily price fluctuations. "
    elif volatility == 'low':
         volatility_str = f"Market volatility is remarkably low, providing high confidence in these steady price projections. "
         
    explanation += volatility_str
    
    # 4. Spike alerts are prioritized at the end for emphasis
    if spike_alert:
         explanation += f"\n\n🚨 {spike_alert}"
         
    return explanation.strip()

if __name__ == "__main__":
    print("Testing Explainable AI Templates:\n")
    
    print("Example 1 (Rising + Spike + Seasonal):")
    print(explain_prediction(
        product_name="Onion",
        trend="increasing",
        volatility="high",
        seasonal_pattern="Historically, Onion runs 18.5% more expensive in October",
        spike_alert="URGENT: Price predicted to spike by 15.2% in 48 hours!"
    ))
    
    print("\nExample 2 (Stable + Low Volatility):")
    print(explain_prediction(
        product_name="Milk",
        trend="stable",
        volatility="low"
    ))
