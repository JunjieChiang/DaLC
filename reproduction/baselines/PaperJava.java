import java.io.*;
import java.lang.reflect.Field;
import java.util.*;
import ceka.converters.FileLoader;
import ceka.core.*;
import ceka.consensus.MajorityVote;
import ceka.consensus.gtic.GTIC;
import ceka.IWBVT.IWBVT;
import weka.classifiers.bayes.NaiveBayes;

/** Portable adapter; the inference calls and missing-value policy match the frozen batch. */
public class PaperJava {
    public static void main(String[] args) throws Exception {
        String method = args[0];
        Class<?> holder = Class.forName("java.lang.Math$RandomNumberGeneratorHolder");
        Field field = holder.getDeclaredField("randomNumberGenerator");
        field.setAccessible(true);
        ((Random) field.get(null)).setSeed(Long.parseLong(args[4]));
        Dataset data = FileLoader.loadFileX(args[1], null, args[2]);
        int target = data.classIndex();
        double[] replacements = new double[data.numAttributes()];
        for (int a = 0; a < data.numAttributes(); a++)
            if (a != target) replacements[a] = data.meanOrMode(a);
        for (int i = 0; i < data.numInstances(); i++)
            for (int a = 0; a < data.numAttributes(); a++)
                if (a != target && data.instance(i).isMissing(a)) data.instance(i).setValue(a, replacements[a]);
        File output = new File(args[3]); output.getParentFile().mkdirs();
        boolean completion = method.equals("WSLC") || method.equals("LDPLC");
        int[] predictions = new int[data.getExampleSize()];
        if (method.equals("WSLC")) {
            Object model = Class.forName("ceka.WSLC.code.wslc").getDeclaredConstructor().newInstance();
            data = (Dataset) model.getClass().getMethod("doInference", Dataset.class).invoke(model, data);
        } else if (method.equals("LDPLC")) {
            Class<?> cls = Class.forName("ceka.LDPLC.LDPLC");
            Object model = cls.getDeclaredConstructor().newInstance();
            cls.getMethod("SetIter", int.class).invoke(model, 5);
            cls.getMethod("SetK", int.class).invoke(model, 5);
            Class<?> qpClass = Class.forName("myqpmatlab.MyQP");
            Object qp = qpClass.getDeclaredConstructor().newInstance();
            try {
                cls.getMethod("SetQP", qpClass).invoke(model, qp);
                cls.getMethod("doInference", Dataset.class).invoke(model, data);
            } finally { qpClass.getMethod("dispose").invoke(qp); }
        } else if (method.equals("GTIC")) {
            File work = new File(output.getParentFile(), "java_work"); work.mkdirs();
            new GTIC(work.getPath() + File.separator).doInference(data);
            for (int i = 0; i < data.getExampleSize(); i++) predictions[i] = data.getExampleByIndex(i).getIntegratedLabel().getValue();
        } else if (method.equals("IWBVT")) {
            new MajorityVote().doInference(data);
            IWBVT model = new IWBVT(); model.setClassifier(new NaiveBayes()); model.buildClassifier2(data);
            for (int i = 0; i < data.getExampleSize(); i++) predictions[i] = (int) model.classifyInstance(data.getExampleByIndex(i));
        } else throw new IllegalArgumentException("Unknown method " + method);
        try (PrintWriter writer = new PrintWriter(new OutputStreamWriter(new FileOutputStream(output), "UTF-8"))) {
            writer.println(completion ? "object,worker,label" : "object,pred");
            for (int i = 0; i < data.getExampleSize(); i++) {
                Example example = data.getExampleByIndex(i);
                if (completion) {
                    MultiNoisyLabelSet labels = example.getMultipleNoisyLabelSet(0);
                    for (int j = 0; j < labels.getLabelSetSize(); j++) {
                        Label label = labels.getLabel(j);
                        writer.println(example.getId() + "," + label.getWorkerId() + "," + label.getValue());
                    }
                } else writer.println(example.getId() + "," + predictions[i]);
            }
        }
    }
}
