# -----------------------------------------------------------------------------
# Main GUI Application (Modular Version)
# -----------------------------------------------------------------------------

import gi
gi.require_version("Gtk", "3.0")

from gi.repository import Gtk, GdkPixbuf
import ai_edge_litert.interpreter as tflite

# Importar módulos
from inference.model import TFLiteModel
from inference.engine import InferenceEngine
from utils.preprocess import preprocess_image
from utils.postprocess import classify
from utils.labels import load_labels

# ========= Constants =========
TF_MODEL = "googlenet_quantized.tflite"
LABELS = "imagenet_labels.txt"
DELEGATE_PATH = "libQnnTFLiteDelegate.so"

# ========= Load labels once =========
labels = load_labels(LABELS)

# ========= Engine Factory =========
def create_engine(use_delegate):
    if use_delegate:
        try:
            delegate_options = {'backend_type': 'htp'}   # Hexagon Tensor Processor (DSP Qualcomm)
            delegate = tflite.load_delegate(DELEGATE_PATH, delegate_options)
            print("INFO: Using QNN delegate (HTP)")
            model = TFLiteModel(TF_MODEL, delegate)
        except Exception as e:
            print(f"WARNING: Delegate failed: {e}")
            print("INFO: Falling back to CPU")
            model = TFLiteModel(TF_MODEL)
    else:
        model = TFLiteModel(TF_MODEL)

    return InferenceEngine(
        model,
        preprocess_image,
        lambda output: classify(output, labels) # postprocess función diferida: se ejecuta después de la inferencia
    )


# ========= Helper =========
def resizeImage(pixbuf):
    original_width = pixbuf.get_width()
    original_height = pixbuf.get_height()

    max_width = 800
    max_height = 600

    scale = min(max_width / original_width, max_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    return new_width, new_height


# ========= GTK GUI =========
class MainWindow(Gtk.Window):
    def __init__(self):
        super().__init__(title="Image Classification (Modular)")
        self.set_default_size(800, 600)

        self.imageFilepath = ""
        self.engine = None  # ✅ nueva variable

        # -------- Layout principal --------
        self.mainBox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.mainBox.set_margin_top(10)
        self.mainBox.set_margin_bottom(10)
        self.mainBox.set_margin_start(10)
        self.mainBox.set_margin_end(10)
        self.add(self.mainBox)

        # -------- Imagen --------
        self.image = Gtk.Image()
        try:
            self.image.set_from_file("MainWindowPic.jpg")
        except Exception:
            self.image.set_from_icon_name("image-missing", Gtk.IconSize.DIALOG)

        self.mainBox.pack_start(self.image, True, True, 0)

        # -------- Panel derecho --------
        self.infoBox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.mainBox.pack_start(self.infoBox, True, True, 0)

        # -------- Selector CPU / Delegate --------
        label = Gtk.Label(label="Select Inference Mode:")
        self.infoBox.pack_start(label, False, False, 10)

        self.cpu_radio = Gtk.RadioButton.new_with_label_from_widget(None, "CPU")
        self.delegate_radio = Gtk.RadioButton.new_with_label_from_widget(self.cpu_radio, "Delegate")

        self.infoBox.pack_start(self.cpu_radio, False, False, 0)
        self.infoBox.pack_start(self.delegate_radio, False, False, 0)

        self.cpu_radio.connect("toggled", self.on_radio_toggled)
        self.delegate_radio.connect("toggled", self.on_radio_toggled)

        # -------- Botón abrir imagen --------
        open_button = Gtk.Button(label="Select Image")
        open_button.connect("clicked", self.on_open_file_clicked)
        self.infoBox.pack_start(open_button, False, True, 10)

        # -------- Botón reprocess --------
        reprocess_button = Gtk.Button(label="Reprocess Image")
        reprocess_button.connect("clicked", self.on_reprocess_image_clicked)
        self.infoBox.pack_start(reprocess_button, False, True, 10)

        # -------- Resultados --------
        self.results = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.infoBox.pack_start(self.results, True, True, 0)

    # ========= Helpers =========
    def use_delegate(self):
        return self.delegate_radio.get_active()

    def on_radio_toggled(self, button):
        if button.get_active():
            print(f"Selected option: {button.get_label()}")
            # ✅ recrear engine al cambiar modo
            self.engine = create_engine(self.use_delegate())

    # ========= Procesamiento =========
    def process_file(self, filepath):
        try:
            # -------- mostrar imagen --------
            pixbuf = GdkPixbuf.Pixbuf.new_from_file(filepath)
            new_width, new_height = resizeImage(pixbuf)
            scaled = pixbuf.scale_simple(new_width, new_height, GdkPixbuf.InterpType.BILINEAR)
            self.image.set_from_pixbuf(scaled)

            # -------- crear engine si no existe --------
            if self.engine is None:
                self.engine = create_engine(self.use_delegate())

            # -------- inferencia --------
            results, inference_time = self.engine.run(filepath)

            # -------- limpiar resultados --------
            for child in self.results.get_children():
                self.results.remove(child)

            # -------- mostrar resultados --------
            for label, percent in results:
                text_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
                bar_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)

                text = Gtk.Label(label=label, xalign=0)
                text.set_size_request(120, -1)

                bar = Gtk.ProgressBar()
                bar.set_fraction(percent / 100.0)
                bar.set_text(f"{percent:.2f}%")
                bar.set_show_text(True)

                text_box.pack_start(text, False, False, 0)
                bar_box.pack_start(bar, True, True, 0)

                self.results.pack_start(text_box, False, False, 0)
                self.results.pack_start(bar_box, False, False, 0)

            # -------- tiempo --------
            time_label = Gtk.Label(label=f"Inference Time: {inference_time:.4f} s")
            self.results.pack_start(time_label, False, False, 20)

            self.results.show_all()

        except Exception as e:
            print("Error:", e)

    # ========= Eventos =========
    def on_open_file_clicked(self, widget):
        dialog = FileBrowser()
        selected = dialog.run_and_get_file()
        self.imageFilepath = selected

        if selected:
            self.process_file(selected)

    def on_reprocess_image_clicked(self, widget):
        if self.imageFilepath:
            self.process_file(self.imageFilepath)


# ========= File Browser =========
class FileBrowser(Gtk.FileChooserDialog):
    def __init__(self):
        super().__init__(title="Choose an image", action=Gtk.FileChooserAction.OPEN)
        self.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
                         Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        self.selected_file = None

    def run_and_get_file(self):
        response = super().run()
        if response == Gtk.ResponseType.OK:
            self.selected_file = self.get_filename()
            print("Selected file:", self.selected_file)
        self.destroy()
        return self.selected_file


# ========= Main =========
def main():
    app = MainWindow()
    app.connect("destroy", Gtk.main_quit)
    app.show_all()
    Gtk.main()


if __name__ == "__main__":
    success, _ = Gtk.init_check()
    if not success:
        print("GTK could not be initialized.")
        exit(1)

    main()