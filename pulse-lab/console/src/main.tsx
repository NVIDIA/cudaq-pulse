import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { sharedRunHash } from "./pulse/browser/portable";
import "./index.css";

// Open a versioned share link, #/s/<version>/<data>, in the Run view before the
// workspace loads, so the shared experiment is imported with it.
const sharedRun = sharedRunHash(window.location.hash);
if (sharedRun) window.history.replaceState(window.history.state, "", sharedRun);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
