# Coin Cell Battery Visual Inspection System

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green)](https://opencv.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)

**Real-time defect detection for coin cell battery assembly lines. 14 inspection items, >95% NG detection accuracy.**

A complete machine vision system for quality control in coin cell battery manufacturing. Combines traditional CV algorithms with deep learning (ResNet34) for defect detection across the entire assembly process — from separator alignment to electrolyte filling.

## Features

- **14 inspection items**: separator offset, electrolyte leakage, electrode defects, casing scratches, etc.
- **Hybrid approach**: Traditional CV (OpenCV) for geometric checks + ResNet34 for texture/anomaly detection
- **Full tkinter GUI**: Real-time camera feed, defect overlay, history browser, parameter tuning panel
- **AI-powered analysis**: Local LLM (BatteryAgent) for root cause reasoning on NG detections
- **SmartAfter integration**: Auto-push alarms to industrial IoT platform with AI diagnostics

## Quick Start

```bash
pip install -r requirements.txt
python battery_inspection_v4.4_ui.py
```

## Dependencies

```
opencv-python>=4.5.0
numpy>=1.19.0
Pillow>=8.0.0
pyzbar>=0.1.9
requests>=2.25.0
```

## Architecture

```
Camera / USB Microscope
        │
        ▼
┌─────────────────────┐
│   Image Acquisition  │  OpenCV VideoCapture
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Defect Detection   │  Traditional CV + ResNet34
│   (14 inspection     │
│    items)            │
└────────┬────────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌──────┐  ┌──────────┐
│  OK  │  │  NG →    │
│ Pass │  │  Alarm +  │
│      │  │  AI Root  │
│      │  │  Cause    │
└──────┘  └──────────┘
              │
              ▼
      ┌──────────────┐
      │  SmartAfter   │  Industrial IoT Platform
      │  Alert System │  (optional)
      └──────────────┘
```

## Context

Part of the 4th-generation coin cell battery assembly line project. This system handles the vision inspection component; the companion [SmartAfter v3.0](https://github.com/lyz/smartafter-v3) platform provides fleet-wide monitoring, alarm management, and knowledge base search.
