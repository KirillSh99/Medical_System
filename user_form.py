import sys
from model_MLP import MedicalMLP
from PyQt5 import QtWidgets, QtCore, QtGui
from functools import lru_cache


class MedicalForm(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.main_layout = QtWidgets.QVBoxLayout(self)

        self.main_layout.addWidget(QtWidgets.QLabel("Фамилия Имя Отчество:"))
        self.name_line = QtWidgets.QLineEdit()
        self.main_layout.addWidget(self.name_line)

        self.main_layout.addWidget(QtWidgets.QLabel("Пол:"))
        self.genderCombo = QtWidgets.QComboBox()
        self.genderCombo.addItems(["Мужской", "Женский"])
        self.main_layout.addWidget(self.genderCombo)

        self.body_layout = QtWidgets.QHBoxLayout()

        self.weightSpinBox = QtWidgets.QSpinBox()
        self.weightSpinBox.setRange(1, 300)
        self.weightSpinBox.setValue(79)

        self.heightSpinBox = QtWidgets.QSpinBox()
        self.heightSpinBox.setRange(1, 250)
        self.heightSpinBox.setValue(179)

        self.diffLabel = QtWidgets.QLabel("превышение веса=0")

        self.body_layout.addWidget(QtWidgets.QLabel("Вес (кг):"))
        self.body_layout.addWidget(self.weightSpinBox)
        self.body_layout.addWidget(QtWidgets.QLabel("Рост (см):"))
        self.body_layout.addWidget(self.heightSpinBox)
        self.body_layout.addWidget(self.diffLabel)

        self.main_layout.addLayout(self.body_layout)

        self.main_layout.addWidget(QtWidgets.QLabel("Пачек сигарет в день:"))
        self.smokingSpinBox = QtWidgets.QDoubleSpinBox()
        self.smokingSpinBox.setRange(0, 10)
        self.smokingSpinBox.setSingleStep(0.5)
        self.main_layout.addWidget(self.smokingSpinBox)

        self.main_layout.addWidget(QtWidgets.QLabel("Алкоголь, грамм в день:"))
        self.alcoholSpinBox = QtWidgets.QSpinBox()
        self.alcoholSpinBox.setRange(0, 5000)
        self.alcoholSpinBox.setSingleStep(100)
        self.main_layout.addWidget(self.alcoholSpinBox)

        self.main_layout.addWidget(QtWidgets.QLabel("Боли в левой половине груди:"))
        self.chestPainCombo = QtWidgets.QComboBox()
        self.chestPainCombo.addItems(["Нет", "Да"])
        self.main_layout.addWidget(self.chestPainCombo)

        self.main_layout.addWidget(QtWidgets.QLabel("Боли в затылочной части:"))
        self.backPainCombo = QtWidgets.QComboBox()
        self.backPainCombo.addItems(["Нет", "Да"])
        self.main_layout.addWidget(self.backPainCombo)

        self.resultLabel = QtWidgets.QLabel("Ожидание расчета...")
        self.main_layout.addWidget(self.resultLabel)

        self.calculateButton = QtWidgets.QPushButton("Дать оценку состояния")
        self.main_layout.addWidget(self.calculateButton)

        self.calculateButton.clicked.connect(self.predict_state)

    @QtCore.pyqtSlot()
    def predict_state(self):
        status = ""
        sex = 0
        chest_pain = 0
        back_pain = 0

        if self.genderCombo.currentText() == "Мужской":
            sex = 0
        else:
            sex = 1

        weight = self.weightSpinBox.value()
        height = self.heightSpinBox.value()
        cigarettes = self.smokingSpinBox.value()
        alcohol = self.alcoholSpinBox.value()

        if self.chestPainCombo.currentText() == "Нет":
            chest_pain = 0
        else:
            chest_pain = 1

        if self.backPainCombo.currentText() == "Нет":
            back_pain = 0
        else:
            back_pain = 1

        model = MedicalMLP(sex, weight, height, cigarettes, alcohol, chest_pain, back_pain)
        y_pred = model.get_result()
        percent = int(y_pred/33 * 100)

        if percent <= 33:
            status = "Низкая вероятность"
        elif percent >= 66:
            status = "Высокая вероятность"
        else:
            status = "Средняя вероятность"

        self.resultLabel.setText(f"{status} {percent}% (Баллы: {int(y_pred)})")

        excess_weight = weight - (height - 100)
        if excess_weight > 0:
            self.diffLabel.setText(f"превышение веса={excess_weight}")
        else:
            self.diffLabel.setText(f"превышение веса=0")

    @lru_cache(maxsize=None)
    def maps(self):
        desktop = QtWidgets.QApplication.desktop()
        x = (desktop.width() - self.width()) // 2
        y = (desktop.height() - self.height()) // 2
        self.move(x, y)


if __name__ == '__main__':
    app = QtWidgets. QApplication(sys. argv)
    window = MedicalForm()

    ico = QtGui. QIcon("images.jpg")
    window. setWindowIcon(ico)
    app. setWindowIcon(ico)

    oImage = QtGui.QImage("fone.jpg")
    sImage = oImage.scaled(QtCore.QSize(800, 610))
    palette = QtGui.QPalette()
    palette.setBrush(QtGui.QPalette.Window, QtGui.QBrush(sImage))
    window.setPalette(palette)

    window.resize(400, 550)
    window. setWindowTitle('Medical System')
    window.maps()

    window. show()
    sys. exit(app. exec_())
