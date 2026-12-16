package com.example.neuralnetwork322

import android.app.Activity
import android.os.Bundle
import android.graphics.Typeface
import android.view.Gravity
import android.widget.*
import android.text.InputType
import kotlin.math.abs

class MainActivity : Activity() {

    private val inputs = listOf(
        "000", "001", "010", "011",
        "100", "101", "110", "111"
    )

    private lateinit var outputs: Array<EditText>
    private lateinit var result: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
        }

        val scroll = ScrollView(this)
        scroll.addView(layout)

        val title = TextView(this).apply {
            text = "Neural Network Calculator 3-2-2"
            textSize = 23f
            gravity = Gravity.CENTER
            setTypeface(null, Typeface.BOLD)
        }

        layout.addView(title)

        val info = TextView(this).apply {
            text = """
                
                Neuronenkonfiguration: 3-2-2
                
                Gewichte: -2 bis +2
                Bias: -3 bis +3
                
                Binäre Schwellwertaktivierung
                
                Wertetabelle eingeben:
                
            """.trimIndent()
            textSize = 16f
        }

        layout.addView(info)

        outputs = Array(8) { i ->

            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }

            val input = TextView(this).apply {
                text = inputs[i]
                textSize = 18f
                setPadding(10, 10, 30, 10)
            }

            val output = EditText(this).apply {
                setText("00")
                textSize = 18f
                inputType = InputType.TYPE_CLASS_NUMBER
                maxLines = 1
                setEms(5)
                gravity = Gravity.CENTER
            }

            row.addView(input)
            row.addView(output)

            layout.addView(row)

            output
        }

        val button = Button(this).apply {
            text = "BERECHNUNG STARTEN"
            textSize = 16f
        }

        layout.addView(button)

        result = TextView(this).apply {
            textSize = 16f
            setPadding(0, 25, 0, 20)
        }

        layout.addView(result)

        button.setOnClickListener {
            calculate()
        }

        setContentView(scroll)
    }

    private fun calculate() {

        val table = Array(8) { i ->
            outputs[i].text.toString().trim()
        }

        if (table.any {
                !it.matches(Regex("[01]{2}"))
            }) {
            result.text =
                "Fehler: Bitte zwei Binärziffern pro Zeile eingeben."
            return
        }

        val target = Array(2) { o ->
            IntArray(8) { i ->
                table[i][o].digitToInt()
            }
        }

        val solution = Solver.solve(target)

        result.text = solution ?: 
            "Keine passende Lösung mit den vorgegebenen Wertebereichen gefunden."
    }
}

data class Neuron(
    val weights: List<Int>,
    val bias: Int,
    val signature: Int,
    val score: Int
)

object Solver {

    private val values = -2..2
    private val biases = -3..3

    private fun activate(sum: Int): Int {
        return if (sum >= 0) 1 else 0
    }

    private fun score(
        weights: List<Int>,
        bias: Int
    ): Int {

        return weights.sumOf { abs(it) * 2 } +
                abs(bias) * 2 +
                weights.count { abs(it) > 1 } * 3 +
                if (abs(bias) > 1) 3 else 0
    }

    private fun hiddenNeurons(): List<Neuron> {

        val best = mutableMapOf<Int, Neuron>()

        for (a in values)
            for (b in values)
                for (c in values)
                    for (bias in biases) {

                        val w = listOf(a, b, c)

                        var signature = 0

                        for (i in 0 until 8) {

                            val x = listOf(
                                (i shr 2) and 1,
                                (i shr 1) and 1,
                                i and 1
                            )

                            val sum =
                                x.indices.sumOf {
                                    x[it] * w[it]
                                } + bias

                            if (activate(sum) == 1) {
                                signature =
                                    signature or (1 shl i)
                            }
                        }

                        val neuron = Neuron(
                            w,
                            bias,
                            signature,
                            score(w, bias)
                        )

                        val old = best[signature]

                        if (old == null ||
                            neuron.score < old.score
                        ) {
                            best[signature] = neuron
                        }
                    }

        return best.values.toList()
    }

    private fun outputNeurons(): Map<Int, Neuron> {

        val best = mutableMapOf<Int, Neuron>()

        for (a in values)
            for (b in values)
                for (bias in biases) {

                    val w = listOf(a, b)

                    var signature = 0

                    for (i in 0..3) {

                        val h1 = (i shr 1) and 1
                        val h2 = i and 1

                        val sum =
                            a * h1 + b * h2 + bias

                        if (activate(sum) == 1) {
                            signature =
                                signature or (1 shl i)
                        }
                    }

                    val neuron = Neuron(
                        w,
                        bias,
                        signature,
                        score(w, bias)
                    )

                    val old = best[signature]

                    if (old == null ||
                        neuron.score < old.score
                    ) {
                        best[signature] = neuron
                    }
                }

        return best
    }

    fun solve(target: Array<IntArray>): String? {

        val hidden = hiddenNeurons()
        val output = outputNeurons()

        var bestScore = Int.MAX_VALUE
        var bestResult: List<Neuron>? = null

        for (h1 in hidden)
            for (h2 in hidden) {

                val seen = Array(2) {
                    IntArray(4) { -1 }
                }

                var valid = true

                for (i in 0 until 8) {

                    val a =
                        (h1.signature shr i) and 1

                    val b =
                        (h2.signature shr i) and 1

                    val pattern = a * 2 + b

                    for (o in 0..1) {

                        val wanted = target[o][i]

                        if (seen[o][pattern] != -1 &&
                            seen[o][pattern] != wanted
                        ) {
                            valid = false
                            break
                        }

                        seen[o][pattern] = wanted
                    }

                    if (!valid) break
                }

                if (!valid) continue

                val masks = IntArray(2)

                for (o in 0..1) {
                    for (p in 0..3) {

                        if (seen[o][p] == 1) {
                            masks[o] =
                                masks[o] or (1 shl p)
                        }
                    }
                }

                val o1 = output[masks[0]] ?: continue
                val o2 = output[masks[1]] ?: continue

                val total =
                    h1.score + h2.score +
                    o1.score + o2.score

                if (total < bestScore) {

                    bestScore = total

                    bestResult = listOf(
                        h1, h2, o1, o2
                    )
                }
            }

        val r = bestResult ?: return null

        return buildString {

            appendLine("BERECHNUNGSERGEBNIS")
            appendLine("==============================")
            appendLine()

            appendLine(
                "H1 Gewichte: ${r[0].weights.joinToString(" ") { format(it) }}"
            )
            appendLine(
                "H1 Bias: ${format(r[0].bias)}"
            )

            appendLine()

            appendLine(
                "H2 Gewichte: ${r[1].weights.joinToString(" ") { format(it) }}"
            )
            appendLine(
                "H2 Bias: ${format(r[1].bias)}"
            )

            appendLine()

            appendLine(
                "O1 Gewichte: ${r[2].weights.joinToString(" ") { format(it) }}"
            )
            appendLine(
                "O1 Bias: ${format(r[2].bias)}"
            )

            appendLine()

            appendLine(
                "O2 Gewichte: ${r[3].weights.joinToString(" ") { format(it) }}"
            )
            appendLine(
                "O2 Bias: ${format(r[3].bias)}"
            )

            appendLine()
            appendLine("==============================")
            appendLine("ERGEBNISKONTROLLE")
            appendLine("==============================")

            for (i in 0 until 8) {

                val h1 = (r[0].signature shr i) and 1
                val h2 = (r[1].signature shr i) and 1

                val actual1 = activate(
                    r[2].weights[0] * h1 +
                    r[2].weights[1] * h2 +
                    r[2].bias
                )

                val actual2 = activate(
                    r[3].weights[0] * h1 +
                    r[3].weights[1] * h2 +
                    r[3].bias
                )

                val actual = "$actual1$actual2"
                val wanted =
                    "${target[0][i]}${target[1][i]}"

                appendLine(
                    "${inputs[i]}  Soll: $wanted  Ist: $actual"
                )
            }

            appendLine()
            appendLine("Alle acht Zeilen wurden überprüft.")
        }
    }

    private fun format(value: Int): String {
        return String.format(
            java.util.Locale.GERMANY,
            "%.2f",
            value.toDouble()
        )
    }
}
