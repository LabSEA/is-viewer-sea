// Perspectiva pinhole sem distorção, no mesmo referencial das calibrações.
// A visão é da cena 3D; não abre o vídeo da câmera nem acompanha o PTZ.
window.CameraPerspective = class CameraPerspective {
  constructor(camera) {
    this.camera = camera;
    this.intrinsics = camera.intrinsics.undistorted;
    this.size = camera.intrinsics.image_size || { width: 1280, height: 720 };
    const rotation = camera.world_to_camera;
    this.view = {
      position: camera.position,
      right: rotation[0].slice(0, 3),
      up: rotation[1].slice(0, 3).map((value) => -value),
      forward: rotation[2].slice(0, 3),
    };
  }

  viewport(width, height) {
    const scale = Math.min(width / this.size.width, height / this.size.height);
    return {
      scale,
      x: (width - this.size.width * scale) / 2,
      y: (height - this.size.height * scale) / 2,
      width: this.size.width * scale,
      height: this.size.height * scale,
    };
  }

  project(point, width, height) {
    const relative = point.map((value, axis) => value - this.view.position[axis]);
    const dot = (vector) => vector.reduce((sum, value, axis) => sum + value * relative[axis], 0);
    const depth = dot(this.view.forward);
    if (depth <= 0.05) return null;
    const x = dot(this.view.right) / depth;
    const y = -dot(this.view.up) / depth;
    const k = this.intrinsics;
    const viewport = this.viewport(width, height);
    return {
      x: viewport.x + viewport.scale * (k[0][0] * x + k[0][1] * y + k[0][2]),
      y: viewport.y + viewport.scale * (k[1][1] * y + k[1][2]),
    };
  }
};

window.populateCameraViews = (cameras) => {
  const selector = document.querySelector("#camera-view");
  for (const camera of cameras) {
    const option = document.createElement("option");
    option.value = camera.id;
    option.textContent = `Câmera ${camera.id}`;
    selector.append(option);
  }
};

// O painel abre somente por ação do usuário e fecha por Escape ou clique fora.
const worldMenu = document.querySelector("#world-menu");
document.addEventListener("pointerdown", (event) => {
  if (!worldMenu.contains(event.target)) worldMenu.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && worldMenu.open) {
    worldMenu.open = false;
    worldMenu.querySelector("summary").focus();
  }
});
