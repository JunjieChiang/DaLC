import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.io.StringReader;
import java.util.ArrayList;
import java.util.HashSet;

import ceka.KFNN.KFNN;
import ceka.core.Category;
import ceka.core.Dataset;
import ceka.core.Example;
import ceka.core.Label;
import ceka.core.Worker;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

/** Creates no trueLabel: only public schema, erased features and noisy votes. */
public final class AdditionalKFNNPrediction {
    private static BufferedReader reader(String path) throws Exception {
        return new BufferedReader(new InputStreamReader(new FileInputStream(path), "UTF-8"));
    }

    private static ArrayList<String> lines(String path) throws Exception {
        ArrayList<String> result = new ArrayList<String>();
        BufferedReader input = reader(path);
        try {
            String line;
            while ((line = input.readLine()) != null) {
                if (!line.trim().isEmpty()) result.add(line.trim());
            }
        } finally { input.close(); }
        return result;
    }

    private static final class FeatureInput {
        Instances instances;
        ArrayList<String> ids;
        int missing;
    }

    private static FeatureInput features(String path, ArrayList<String> publicIds,
                                         ArrayList<String> publicClasses) throws Exception {
        BufferedReader input = reader(path);
        StringBuilder arff = new StringBuilder();
        ArrayList<String> mapped = new ArrayList<String>();
        boolean idMap = false;
        try {
            String line;
            while ((line = input.readLine()) != null) {
                if (line.trim().equalsIgnoreCase("@ID-MAP")) { idMap = true; continue; }
                if (idMap) {
                    if (!line.trim().isEmpty()) mapped.add(line.trim());
                } else arff.append(line).append('\n');
            }
        } finally { input.close(); }
        Instances instances = new Instances(new StringReader(arff.toString()));
        int last = instances.numAttributes() - 1;
        if (last < 1 || !instances.attribute(last).name().equalsIgnoreCase("class"))
            throw new IllegalArgumentException("The excluded class attribute must be last");
        instances.setClassIndex(last);
        if (!instances.classAttribute().isNominal() ||
            instances.classAttribute().numValues() != publicClasses.size())
            throw new IllegalArgumentException("ARFF class schema differs from public classes");
        for (int c = 0; c < publicClasses.size(); c++) {
            if (!instances.classAttribute().value(c).equals(publicClasses.get(c)))
                throw new IllegalArgumentException("Class values must be public consecutive integer IDs");
        }
        if (!idMap) {
            for (int i = 0; i < instances.numInstances(); i++) mapped.add(String.valueOf(i));
        }
        if (mapped.size() != instances.numInstances() ||
            new HashSet<String>(mapped).size() != mapped.size() ||
            !new HashSet<String>(mapped).equals(new HashSet<String>(publicIds)))
            throw new IllegalArgumentException("Feature object map does not match the public cohort");
        int missing = 0;
        for (int a = 0; a < last; a++) {
            if (!instances.attribute(a).isNumeric() && !instances.attribute(a).isNominal())
                throw new IllegalArgumentException("Author KFNN supports numeric or nominal attributes only");
        }
        for (int i = 0; i < instances.numInstances(); i++) {
            if (!instances.instance(i).classIsMissing())
                throw new IllegalArgumentException("True class values must be erased before inference");
            for (int a = 0; a < last; a++) if (instances.instance(i).isMissing(a)) missing++;
        }
        if (missing > 0) {
            ReplaceMissingValues filter = new ReplaceMissingValues();
            filter.setInputFormat(instances);
            instances = Filter.useFilter(instances, filter);
        }
        for (int i = 0; i < instances.numInstances(); i++) {
            instances.instance(i).setClassMissing();
            for (int a = 0; a < last; a++) {
                if (!Double.isFinite(instances.instance(i).value(a)))
                    throw new IllegalArgumentException("Non-finite feature remains after unsupervised imputation");
            }
        }
        FeatureInput result = new FeatureInput();
        result.instances = instances; result.ids = mapped; result.missing = missing;
        return result;
    }

    private static Dataset dataset(FeatureInput input, ArrayList<String> classes,
                                   String annotationPath) throws Exception {
        Dataset dataset = new Dataset(input.instances, 0);
        for (String value : classes) dataset.addCategory(new Category(null, value));
        for (int i = 0; i < input.instances.numInstances(); i++)
            dataset.addExample(new Example(input.instances.instance(i), input.ids.get(i)));
        BufferedReader votes = reader(annotationPath);
        try {
            String line;
            while ((line = votes.readLine()) != null) {
                String[] parts = line.split("\\t", -1);
                if (parts.length != 3) throw new IllegalArgumentException("Invalid noisy vote row");
                Example example = dataset.getExampleById(parts[1]);
                if (example == null) throw new IllegalArgumentException("No feature row for annotation object");
                int value = Integer.parseInt(parts[2]);
                if (value < 0 || value >= classes.size()) throw new IllegalArgumentException("Unknown noisy class");
                Worker worker = dataset.getWorkerById(parts[0]);
                if (worker == null) dataset.addWorker(worker = new Worker(parts[0]));
                Label label = new Label(null, parts[2], parts[1], parts[0]);
                worker.addNoisyLabel(label); example.addNoisyLabel(label);
            }
        } finally { votes.close(); }
        return dataset;
    }
}
