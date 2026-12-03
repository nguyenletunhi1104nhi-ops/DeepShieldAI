import {defineConfig} from 'vite';

// Keep browser requests same-origin in development, just as the FastAPI build mount.
const target=process.env.DEEPSHIELD_API_URL||'http://127.0.0.1:8000';
export default defineConfig({server:{host:'127.0.0.1',proxy:{
 '/api':{target,changeOrigin:false},
 '/health':{target,changeOrigin:false},
}}});
