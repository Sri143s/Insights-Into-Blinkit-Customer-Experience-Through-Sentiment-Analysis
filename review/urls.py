from django.contrib import admin
from django.urls import path,include
from . import views

urlpatterns = [
    path('',views.index, name='index'),
    path('about/', views.about, name='about'),
    path('result/', views.result, name='result'),
    path('product/', views.product, name='product'),
    path('signup/', views.signup, name='signup'),
    path('signin/', views.signin, name='signin'),
    path('signout/', views.signout, name='signout'),
    path('Home/', views.Home, name='Home'),
    path('it/', views.it, name='it'),
    path('notebook_raw/', views.notebook_raw, name='notebook_raw'),
    path('api/analyze/', views.analyze_sentiment_api, name='analyze_api'),
]