// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { dismissToast, useToasts } from "./toast";
import { Icon } from "./icons";

export default function Toaster() {
  const items = useToasts();
  return <div className="pl-toasts" role="status" aria-live="polite" aria-atomic="false">
    {items.map(item => <div key={item.id} className={`pl-toast pl-toast--${item.tone ?? "neutral"}`}>
      <span className="pl-toast__message">{item.message}</span>
      {item.action && <button type="button" className="pl-toast__action" onClick={() => { item.action?.run(); dismissToast(item.id); }}>{item.action.label}</button>}
      <button type="button" className="pl-icon-button pl-toast__close" aria-label="Dismiss notification" onClick={() => dismissToast(item.id)}>
        <Icon name="close" size={14} />
      </button>
    </div>)}
  </div>;
}
