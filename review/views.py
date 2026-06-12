import warnings
warnings.filterwarnings('ignore')
from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
import numpy as np
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


# Sentiment Analysis Page Logic
from django.shortcuts import render
import pickle

# Load trained model + vectorizer once when server starts
with open("sentiment_model.pkl", "rb") as f:
    sentiment_model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


@login_required(login_url='signin')
def Home(request):
    if request.method == 'POST':
        message = request.POST.get('message', '')

        if message.strip() != "":
            # Transform input
            vect_text = vectorizer.transform([message])
            pred_proba = sentiment_model.predict_proba(vect_text)[0]
            pred = int(sentiment_model.predict(vect_text))  # fix: convert to int

            # Sentiment Mapping
            sentiment_labels = {0: "Negative", 1: "Neutral", 2: "Positive"}
            sentiment = sentiment_labels.get(pred, "Unknown")

            if sentiment == "Positive":
                color = "#10b981"
            elif sentiment == "Negative":
                color = "#ef4444"
            else:
                color = "#f59e0b"

            # Confidence based on real class probabilities
            confidence_val = pred_proba[pred] * 100
            confidence = f"{confidence_val:.2f}%"

            # ===== Category Prediction (Rule-based quick fix) =====
            msg_lower = message.lower()

            if any(word in msg_lower for word in ["delivery", "late", "packaging", "courier"]):
                category = "Delivery"
            elif any(word in msg_lower for word in ["taste", "quality", "fresh", "product", "damaged"]):
                category = "Product Quality"
            elif any(word in msg_lower for word in ["app", "login", "payment", "experience"]):
                category = "App Experience"
            else:
                category = "Customer Service"

            # Send context to template
            context = {
                "model_name": "Bi-LSTM (Sklearn Hybrid)",
                "sentiment": sentiment,
                "confidence": confidence,
                "category": category,
                "review_text": message,
                "color": color
            }

            return render(request, "result.html", context)

    return render(request, 'Home.html')




def index(request):
    return render(request, 'index.html') 




@login_required(login_url='signin')
def result(request):
    return render(request, 'result.html')


def product(request):
    return render(request, 'product.html')


def signup(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        name = request.POST.get('name')
        email = request.POST.get('mail')
        number = request.POST.get('number')
        password = request.POST.get('password')

        if User.objects.filter(username=username).exists():
            messages.error(request, "Username already taken")
            return redirect('signup')
        if User.objects.filter(email=email).exists():
            messages.error(request, "Email already registered")
            return redirect('signup')

        try:
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=name
            )
            user.save()
            messages.success(request, "User created successfully")
            return redirect('signin')
        except Exception as e:
            messages.error(request, f"Error creating user: {str(e)}")
            return redirect('signup')

    return render(request, 'signup.html')


def signin(request):
    if request.method == 'POST':
        email = request.POST['email']
        password = request.POST['password']

        try:
            user_obj = User.objects.get(email=email)
            username = user_obj.username
            user = authenticate(request, username=username, password=password)
            
            if user is not None:
                login(request, user)
                messages.success(request, "Logged in successfully")
                return redirect('Home')
            else:
                messages.error(request, "Invalid credentials")
                return redirect('signin')

        except User.DoesNotExist:
            messages.error(request, "Email not found")
            return redirect('signin')

    return render(request, 'signin.html')


@login_required(login_url='signin')
def about(request): 
    return render(request, 'about.html')


@login_required(login_url='signin')
def it(request):
    return render(request, 'it.html')


@login_required(login_url='signin')
def notebook_raw(request):
    return render(request, 'notebook_raw.html')


def signout(request):
    logout(request)
    messages.success(request, "Logged out successfully")
    return redirect('signin')



@csrf_exempt
def analyze_sentiment_api(request):
    if request.method == 'POST':
        import json
        message = ""
        if request.content_type == 'application/json':
            try:
                data = json.loads(request.body)
                message = data.get('message', '')
            except Exception:
                pass
        else:
            message = request.POST.get('message', '')

        if message.strip() != "":
            # Transform input
            vect_text = vectorizer.transform([message])
            pred_proba = sentiment_model.predict_proba(vect_text)[0]
            pred = int(sentiment_model.predict(vect_text))  # convert to int

            # Sentiment Mapping
            sentiment_labels = {0: "Negative", 1: "Neutral", 2: "Positive"}
            sentiment = sentiment_labels.get(pred, "Unknown")

            if sentiment == "Positive":
                color = "green"
            elif sentiment == "Negative":
                color = "red"
            else:
                color = "orange"

            # Confidence is the probability of the predicted class
            confidence_val = pred_proba[pred] * 100
            confidence = f"{confidence_val:.2f}%"

            # Category Prediction
            msg_lower = message.lower()
            if any(word in msg_lower for word in ["delivery", "late", "packaging", "courier", "speed", "time", "boy"]):
                category = "Delivery"
            elif any(word in msg_lower for word in ["taste", "quality", "fresh", "product", "damaged", "rotten", "expire"]):
                category = "Product Quality"
            elif any(word in msg_lower for word in ["app", "login", "payment", "experience", "ui", "ux", "checkout", "error"]):
                category = "App Experience"
            else:
                category = "Customer Service"

            # Compile probability details for progress bars
            probabilities = {
                "Negative": round(float(pred_proba[0]) * 100, 1),
                "Neutral": round(float(pred_proba[1]) * 100, 1),
                "Positive": round(float(pred_proba[2]) * 100, 1)
            }

            return JsonResponse({
                "status": "success",
                "sentiment": sentiment,
                "confidence": confidence,
                "category": category,
                "color": color,
                "probabilities": probabilities,
                "review_text": message
            })
        
        return JsonResponse({"status": "error", "message": "Message is empty"}, status=400)
    
    return JsonResponse({"status": "error", "message": "Only POST requests are allowed"}, status=405)

