import React from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.jsx'
import './index.css'

// StrictMode is removed here to prevent double-mounting the WebGL canvas
createRoot(document.getElementById('root')).render(
    <App />
)