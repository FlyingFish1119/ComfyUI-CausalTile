import { app } from "../../scripts/app.js";

const NODE_NAME = "LLMMultiImageToPrompt";
const IMAGE_PORT_RE = /^image_(\d+)$/;

function getImageSlotIndices(node) {
  const slots = [];
  if (!node.inputs) return slots;
  for (let i = 0; i < node.inputs.length; i++) {
    const match = IMAGE_PORT_RE.exec(node.inputs[i].name);
    if (match) {
      slots.push({ slotIndex: i, num: Number(match[1]), input: node.inputs[i] });
    }
  }
  return slots;
}

function syncImageInputs(node) {
  let slots = getImageSlotIndices(node);
  if (!slots.length) {
    node.addInput("image_0", "IMAGE");
    return;
  }

  // 从末尾收起多余的连续未连接端口，仅保留最后一个空端口
  while (slots.length >= 2) {
    const last = slots[slots.length - 1];
    const prev = slots[slots.length - 2];
    if (last.input.link == null && prev.input.link == null) {
      node.removeInput(last.slotIndex);
      slots = getImageSlotIndices(node);
    } else {
      break;
    }
  }

  // 如果最后一个 image_* 已连线，自动追加下一个编号端口
  const tail = slots[slots.length - 1];
  if (tail && tail.input.link != null) {
    const maxNum = slots.reduce((acc, item) => Math.max(acc, item.num), -1);
    node.addInput(`image_${maxNum + 1}`, "IMAGE");
  }

  const computed = node.computeSize();
  node.setSize([
    Math.max(node.size?.[0] ?? 0, computed[0]),
    Math.max(node.size?.[1] ?? 0, computed[1]),
  ]);
  node.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "CausalTile.LLMMultiImageToPrompt",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;

    const origOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const res = origOnNodeCreated?.apply(this, arguments);
      syncImageInputs(this);
      return res;
    };

    const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (type) {
      const res = origOnConnectionsChange?.apply(this, arguments);
      // LiteGraph.INPUT === 1；加载整张工作流期间先跳过，等 configure 完成后统一同步
      if (!app?.configuringGraph && !this._causalTileConfiguring && type === 1) {
        syncImageInputs(this);
      }
      return res;
    };

    const origOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      this._causalTileConfiguring = true;
      try {
        return origOnConfigure?.apply(this, arguments);
      } finally {
        setTimeout(() => {
          this._causalTileConfiguring = false;
          syncImageInputs(this);
        }, 0);
      }
    };
  },
});
